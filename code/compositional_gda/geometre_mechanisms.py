"""Isolate membership removal and a source-grounded answer containment extension."""
import json
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda import debug_train
from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, read_json, sha, write_json
from compositional_gda.debug_train import STRUCTURES, main as debug_main
from compositional_gda.geometre_hardneg import MiningRun
from compositional_gda.models import GeometrEPath


class MechanismGeometrE(GeometrEPath):
    """Keep source query geometry while disabling membership and varying answers."""

    def auxiliary_losses(self):
        return {}

    def score(self, query, entities, negative=False):
        if self.answer_geometry == 'point':
            return super().score(query, entities, negative)
        center, offset = (part.unsqueeze(1) for part in query)
        point = self.answer_points(entities)
        answer_offset = self.offset_embedding(entities).abs()
        outside = torch.relu((point - center).abs() + answer_offset - offset).sum(-1)
        lower, upper = center - offset, center + offset
        inside = (center - torch.minimum(upper, torch.maximum(lower, point))).abs().sum(-1)
        return self.gamma - outside - self.alpha * inside


def width_summary(values):
    flat = values.detach().float().reshape(-1)
    return {'mean': float(flat.mean()), 'quantiles_0_25_50_75_100': torch.quantile(flat, torch.tensor([0., .25, .5, .75, 1.], device=flat.device)).cpu().tolist(),
            'fraction_le_1e-6': float((flat <= 1e-6).float().mean()), 'fraction_le_1e-3': float((flat <= 1e-3).float().mean())}


class MechanismRun(MiningRun):
    """Fresh matched no-membership arms with saved containment and width evidence."""

    def __init__(self, args):
        super().__init__(args)
        self.mechanism = read_json(args.config)['mechanism']
        if self.mechanism not in ({'membership': 'disabled', 'answer_geometry': 'point'}, {'membership': 'disabled', 'answer_geometry': 'box'}):
            raise ValueError('Only reviewed no-membership point/box arms are supported')
        if self.selection['mode'] != 'uniform' or self.config['steps'] != 10000:
            raise ValueError('Mechanism arms require uniform selection and 10000 updates')
        if type(self.model) is not GeometrEPath or self.model.with_answer_embedding:
            raise ValueError('Mechanism variant requires the exact shared-center GeometrE model')
        self.model.__class__ = MechanismGeometrE
        self.model.answer_geometry = self.mechanism['answer_geometry']
        self.identity['mechanism'] = self.mechanism
        self.identity['source']['geometre_mechanisms.py'] = sha(__file__)
        self.identity['protocol']['loss'] = 'unchanged mixed query_loss; membership disabled'
        self.identity['protocol']['answer_score'] = 'source point score' if self.model.answer_geometry == 'point' else 'experimental outside=sum(relu(abs(answer_center-query_center)+abs(answer_offset)-query_offset)); source alpha center-inside retained'
        self.identity_sha256 = canonical_sha(self.identity)

    def log(self, record):
        if record['event'] == 'train':
            record['membership_loss'] = 0.0
            record['membership_gradient_norm'] = 0.0
        if self.device.type == 'cuda':
            record['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(self.device)
            record['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved(self.device)
        return super().log(record)

    def fit(self, step):
        super().fit(step)
        checkpoint = f'checkpoints/step-{step:06d}.pt'
        payload = torch.load(self.path(checkpoint), map_location='cpu', weights_only=True)
        payload['mechanism'] = self.mechanism
        atomic_torch_save(self.path(checkpoint), payload)
        self.artifacts[checkpoint] = sha(self.path(checkpoint))
        del payload
        summary = {'step': step, 'effective_answer_geometry': self.model.answer_geometry, 'structures': {}}
        genes = torch.as_tensor(self.gene_ids, device=self.device)
        with torch.no_grad():
            summary['all_gene_raw_absolute_offsets'] = width_summary(self.model.offset_embedding(genes).abs())
            raw = {}
            for name in STRUCTURES:
                a = self.arrays
                anchor_ids = torch.as_tensor(a[name + '_anchors'], device=self.device)
                path = torch.as_tensor(np.broadcast_to(a[name + '_path'], (len(anchor_ids), len(a[name + '_path']))).copy(), device=self.device)
                center, offset = self.model.encode(anchor_ids, path)
                targets = torch.as_tensor(a[name + '_positives'], device=self.device)
                target_points = self.model.answer_points(targets)
                target_raw_width = self.model.offset_embedding(targets).abs()
                target_width = target_raw_width if self.model.answer_geometry == 'box' else torch.zeros_like(target_raw_width)
                outside = torch.relu((target_points - center).abs() + target_width - offset).sum(-1)
                candidate_ids = a[name + '_candidates']
                containment = np.empty((len(anchor_ids), len(candidate_ids)), dtype=bool)
                for lo in range(0, len(candidate_ids), 512):
                    ids = torch.as_tensor(candidate_ids[lo:lo + 512], device=self.device)
                    point = self.model.answer_points(ids)
                    width = self.model.offset_embedding(ids).abs() if self.model.answer_geometry == 'box' else torch.zeros_like(point)
                    for qlo in range(0, len(anchor_ids), 16):
                        violation = torch.relu((point[None] - center[qlo:qlo + 16, None]).abs() + width[None] - offset[qlo:qlo + 16, None]).sum(-1)
                        containment[qlo:qlo + 16, lo:lo + len(ids)] = (violation == 0).cpu().numpy()
                eligible_counts, contained_counts, diagnostic_negatives = [], [], []
                known_positive_counts, known_contained_counts = [], []
                rng = np.random.default_rng(117)
                for row in range(len(anchor_ids)):
                    start, end = a[name + '_answer_offsets'][row:row + 2]
                    known_columns = a[name + '_answer_columns'][start:end]
                    known_positive_counts.append(len(known_columns))
                    known_contained_counts.append(int(containment[row, known_columns].sum()))
                    keep = np.ones(len(candidate_ids), dtype=bool)
                    keep[known_columns] = False
                    negative_ids = candidate_ids[keep]
                    diagnostic_negatives.append(rng.choice(negative_ids, size=32, replace=True))
                    eligible_counts.append(len(negative_ids))
                    contained_counts.append(int(containment[row, keep].sum()))
                eligible_counts = np.asarray(eligible_counts)
                contained_counts = np.asarray(contained_counts)
                diagnostic_negatives = np.asarray(diagnostic_negatives)
                negative_raw_width = self.model.offset_embedding(torch.as_tensor(diagnostic_negatives, device=self.device)).abs()
                entry = {'query_widths': width_summary(offset), 'true_answer_raw_widths': width_summary(target_raw_width),
                         'true_answer_effective_widths': width_summary(target_width), 'diagnostic_false_answer_raw_widths': width_summary(negative_raw_width),
                         'diagnostic_false_answer_effective_widths': width_summary(negative_raw_width if self.model.answer_geometry == 'box' else torch.zeros_like(negative_raw_width)), 'true_containment_fraction': float((outside == 0).float().mean()),
                         'false_containment_macro_fraction': float(np.mean(contained_counts / eligible_counts)),
                         'false_containment_micro_fraction': float(contained_counts.sum() / eligible_counts.sum()),
                         'true_outside_mean': float(outside.mean()),
                         'known_positive_containment_macro_fraction': float(np.mean(np.asarray(known_contained_counts) / np.asarray(known_positive_counts))),
                         'known_positive_containment_micro_fraction': float(sum(known_contained_counts) / sum(known_positive_counts)), 'center_coefficient_abs_mean': float(self.model.center_mul(path[0]).prod(0).abs().mean()),
                         'offset_coefficient_abs_mean': float(self.model.offset_mul(path[0]).prod(0).abs().mean())}
                summary['structures'][name] = entry
                raw.update({name + '_positive_outside': outside.cpu().numpy(), name + '_positive_raw_width_mean': target_raw_width.mean(-1).cpu().numpy(),
                            name + '_query_width_mean': offset.mean(-1).cpu().numpy(), name + '_false_contained_counts': contained_counts,
                            name + '_false_eligible_counts': eligible_counts, name + '_diagnostic_negative_ids': diagnostic_negatives, name + '_known_positive_counts': np.asarray(known_positive_counts),
                            name + '_known_positive_contained_counts': np.asarray(known_contained_counts)})
        filename = f'geometry/step-{step:06d}.json'
        write_json(self.path(filename), summary)
        self.artifacts[filename] = sha(self.path(filename))
        filename = f'geometry/step-{step:06d}.npz'
        atomic_savez(self.path(filename), **raw)
        self.artifacts[filename] = sha(self.path(filename))


def main():
    debug_train.DebugRun = MechanismRun
    return debug_main()


if __name__ == '__main__':
    sys.exit(main())
