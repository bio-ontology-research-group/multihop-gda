"""Matched uniform versus detached hard-negative selection on frozen queries."""
import hashlib
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha
from compositional_gda.debug_train import DebugRun, main as debug_main
from compositional_gda import debug_train


class MiningRun(DebugRun):
    """Retain the diagnostic objective and change only negative selection."""

    def __init__(self, args):
        super().__init__(args)
        self.selection = read_json(args.config)['negative_selection']
        if self.selection['mode'] not in ('uniform', 'hard') or self.selection['proposals'] != 256 or self.config['negative_sample_size'] != 32:
            raise ValueError('Expected uniform/hard 32 of 256 proposal protocol')
        if self.debug['negative_pool'] != 'candidate_genes' or self.positive_sampling != 'fixed':
            raise ValueError('Only fixed-positive gene-negative diagnostic is supported')
        self.identity['format'] = 'compositional-geometre-negative-selection/1'
        self.identity['negative_selection'] = self.selection
        self.identity['negative_selection']['generator'] = {'query_rng': 'NumPy default_rng SeedSequence(seed, spawn_key=(901,))', 'proposal_rng': 'NumPy default_rng SeedSequence(seed, spawn_key=(900,))', 'draw_size': 512, 'filter': 'complete known answers', 'accept': 'first256 accepted draws', 'replacement': True}
        self.identity['source']['geometre_hardneg.py'] = sha(__file__)
        self.identity['protocol']['negative_selection'] = 'detached 256 filtered proposals; first32 uniform or stable top32 hard; replacement retained'
        self.identity_sha256 = canonical_sha(self.identity)
        self.mining = {}
        self.audit = {}

    def batch(self, name):
        a = self.arrays
        positions = self.positive_rng.integers(len(a[name + '_anchors']), size=self.config['batch_size'] // 2)
        positives = a[name + '_positives'][positions].copy()
        for row, target in zip(positions, positives):
            start = a[name + '_answer_offsets'][row]
            known = self.known_answers[name][row]
            self.exposures[name][start + int(np.flatnonzero(known == target)[0])] += 1
        self.batch_positions = positions
        self.batch_fixed_positives = positives
        proposals, counts = [], []
        for row in positions:
            answers = self.known_answers[name][row]
            counts.append(len(answers))
            accepted, size = [], 0
            while size < self.selection['proposals']:
                draw = self.negative_rng.choice(self.pool, size=2 * self.selection['proposals'])
                draw = draw[~np.isin(draw, answers)]
                accepted.append(draw)
                size += len(draw)
            proposals.append(np.concatenate(accepted)[:self.selection['proposals']])
        proposals = np.asarray(proposals)
        anchors = a[name + '_anchors'][positions]
        paths = np.broadcast_to(a[name + '_path'], (len(positions), len(a[name + '_path']))).copy()
        tensor = lambda value: torch.as_tensor(value, device=self.device)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        score_started = time.monotonic()
        with torch.no_grad():
            query = self.model.encode(tensor(anchors), tensor(paths))
            scores = self.model.score(query, tensor(proposals), negative=True)
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Nonfinite proposal score')
            score_array = scores.cpu().numpy()
            scoring_seconds = time.monotonic() - score_started
            selection_started = time.monotonic()
            if self.selection['mode'] == 'hard':
                indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :self.config['negative_sample_size']].cpu().numpy()
            else:
                indices = np.broadcast_to(np.arange(self.config['negative_sample_size']), (len(positions), self.config['negative_sample_size'])).copy()
            selection_seconds = time.monotonic() - selection_started
        selected = np.take_along_axis(proposals, indices, axis=1)
        selected_scores = np.take_along_axis(score_array, indices, axis=1)
        digest = lambda value: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        self.mining[name] = {'proposal_stream_sha256': digest(proposals), 'selected_position_sha256': digest(indices),
                             'selected_id_sha256': digest(selected), 'proposal_score_mean': float(score_array.mean()),
                             'proposal_score_max_mean': float(score_array.max(1).mean()), 'selected_score_mean': float(selected_scores.mean()),
                             'selected_score_min_mean': float(selected_scores.min(1).mean()),
                             'selected_duplicate_count': int(sum(len(row) - len(np.unique(row)) for row in selected)),
                             'proposals_per_query': self.selection['proposals'], 'selected_per_query': self.config['negative_sample_size'], 'proposal_scoring_seconds': scoring_seconds, 'selection_seconds': selection_seconds, 'proposal_score_count': int(proposals.size)}
        self.audit[name] = {'proposals': proposals, 'proposal_scores': score_array, 'selected_positions': indices,
                            'selected_ids': selected, 'anchors': anchors, 'positive_ids': positives, 'sample_rows': positions}
        values = (anchors, paths, positives, selected, np.sqrt(1 / (4 + np.asarray(counts))).astype(np.float32))
        return [tensor(value) for value in values], 1.0, [int(selected.size), 0, 0, 0]

    def log(self, record):
        if record['event'] == 'train':
            record['mining'] = self.mining.copy()
            if record['step'] == 1 or record['step'] % self.debug['fit_every'] == 0:
                for name, arrays in self.audit.items():
                    filename = f'proposal-audit/step-{record["step"]:06d}-{name}.npz'
                    atomic_savez(self.path(filename), **arrays)
                    self.artifacts[filename] = sha(self.path(filename))
        return super().log(record)


def main():
    debug_train.DebugRun = MiningRun
    return debug_main()


if __name__ == '__main__':
    sys.exit(main())
