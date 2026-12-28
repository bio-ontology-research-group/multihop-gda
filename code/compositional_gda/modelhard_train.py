"""Match context and model-selected negative support without changing shared-query training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.intersection_train import Pilot, sample_rows


class ModelHardPilot(Pilot):
    """Reuse the reviewed shared objective while matching detached proposal compute."""

    def __init__(self, args):
        selection = read_json(args.negative_config)
        expected = {'proposal_count': 512, 'uniform_count': 16, 'hard_count': 16,
                    'proposal_distribution': 'uniform full typed gene nonanswers with replacement',
                    'selection_gradient': 'detached scoring and stable position sort; selected IDs rescored with gradients',
                    'ties': 'descending score, ascending proposal position', 'duplicate_policy': 'retain proposal positions and repeated genes',
                    'rng': {'base_queries': 900, 'base_values': 901, 'aux_queries': 902, 'aux_positive': 904,
                            'aux_uniform': 905, 'aux_context': 906, 'aux_proposals': 907}}
        if set(selection) != set(expected) | {'selection_mode'} or any(selection[k] != v for k, v in expected.items()) or selection['selection_mode'] not in ('context', 'model'):
            raise ValueError('Negative configuration differs from reviewed two-arm design')
        super().__init__(args)
        if self.mode != 'shared':
            raise ValueError('Model-hard comparison requires shared-conjunction supervision')
        self.selection = selection
        self.rng.pop('aux_values')
        for name in ('aux_positive', 'aux_uniform', 'aux_context', 'aux_proposals'):
            self.rng[name] = np.random.default_rng(selection['rng'][name])
        self.metadata['k1_panel'] = []
        for row in self.metadata['panel']:
            anchors = row['anchors']
            chosen = min(anchors, key=lambda p: hashlib.sha256(f'119|{row["disease"]}|{p}'.encode()).digest())
            self.metadata['k1_panel'].append({'disease': row['disease'], 'anchors': [chosen],
                                              'association_answers': row['association_answers']})
        self.identity['evaluation_sha256'] = canonical_sha(self.metadata)
        self.identity['k1_diagnostic'] = {'seed': 119, 'steps': [0, 10000], 'operator': 'exact inverse2hop path bypass; all readouts coincide'}
        self.identity['negative_selection'] = selection
        self.identity['sources']['modelhard_train.py'] = sha(__file__)
        self.identity['aux_sampling'] = 'same shared queries/positives/uniform IDs/fullgene proposals; context16 versus detached modeltop16 from512; all proposals scored/sorted in both arms'
        self.identity_sha256 = canonical_sha(self.identity)
        write_json(self.root / 'identity.json', self.identity)
        write_json(self.root / 'evaluation.json', self.metadata)
        self.mining_audit = []
        self.last_mining = None
        self.eligible = [self.gene_pool[~np.isin(self.gene_pool, row['shared_answers'])] for row in self.bank['queries']]
        if any(not len(pool) for pool in self.eligible):
            raise ValueError('An auxiliary query has no eligible gene negatives')

    def batch(self):
        started = time.monotonic()
        base_rows = (self.rng['base_queries'].random(96) * len(self.index)).astype(np.int64)
        aux_rows = (self.rng['aux_queries'].random(32) * 128).astype(np.int64)
        branches = (self.rng['aux_queries'].random(32) * 2).astype(np.int64)
        positives, negatives, counts = [], [], []
        for query in base_rows:
            answers = self.base_answers[query]
            positives.append(sample_rows(self.rng['base_values'], answers, 1)[0])
            negatives.append(self.base_negative(query))
            counts.append(len(answers))
        anchors, uniforms, contexts, proposals = [], [], [], []
        fallback, original_sizes = [], []
        for row in aux_rows:
            record = self.bank['queries'][row]
            answers = record['shared_answers']
            hard = record['shared_hard_pool']
            pool = self.eligible[row]
            anchors.append(record['anchors'])
            positives.append(sample_rows(self.rng['aux_positive'], answers, 1)[0])
            counts.append(len(answers))
            original_sizes.append(len(hard))
            fallback.append(not len(hard))
            if set(hard) & set(answers):
                raise ValueError('Context negative pool contains a complete answer')
            uniforms.append(sample_rows(self.rng['aux_uniform'], pool, 16))
            contexts.append(sample_rows(self.rng['aux_context'], hard if hard else pool, 16))
            proposals.append(sample_rows(self.rng['aux_proposals'], pool, 512))
        anchors = np.asarray(anchors, dtype=np.int64)
        uniforms, contexts, proposals = (np.asarray(values, dtype=np.int64) for values in (uniforms, contexts, proposals))
        prepare_seconds = time.monotonic() - started
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        score_started = time.monotonic()
        with torch.no_grad():
            query = self.model.conjunction(self.tensor(anchors), self.relations, 'shared')
            proposal_scores = self.model.carrier_score(query, self.tensor(proposals)).cpu().numpy()
        if not np.isfinite(proposal_scores).all():
            raise FloatingPointError('Nonfinite detached proposal scores')
        score_seconds = time.monotonic() - score_started
        select_started = time.monotonic()
        positions = np.argsort(-proposal_scores, axis=1, kind='stable')[:, :16]
        top_ids = np.take_along_axis(proposals, positions, axis=1)
        selected = contexts if self.selection['selection_mode'] == 'context' else top_ids
        selection_seconds = time.monotonic() - select_started
        different_witness = 0
        outside_union = 0
        for i, row in enumerate(aux_rows):
            record = self.bank['queries'][row]
            negatives.append(np.concatenate((uniforms[i], selected[i])))
            different_witness += int(np.isin(selected[i], record['different_witness_hard_pool']).sum())
            union = np.unique(np.concatenate(record['branch_gene_answers']))
            outside_union += int((~np.isin(selected[i], union)).sum())
        self.mining_audit.append({'proposal_ids': proposals.astype(np.int32), 'proposal_scores': proposal_scores,
                                  'stable_top_positions': positions.astype(np.int32), 'context_ids': contexts.astype(np.int32),
                                  'uniform_ids': uniforms.astype(np.int32), 'selected_hard_ids': selected.astype(np.int32),
                                  'aux_rows': aux_rows.astype(np.int32)})
        self.last_mining = {'prepare_seconds': prepare_seconds, 'proposal_scoring_seconds': score_seconds,
                            'selection_seconds': selection_seconds, 'proposal_logit_count': 32 * 512,
                            'selected_hard_outside_branch_union': outside_union,
                            'selected_hard_different_witness': different_witness,
                            'context_sampler_fallback_slots': sum(fallback),
                            'mining_score_scope': 'finite shared carrier used by training; strict inference mask not applied',
                            'selected_hard_unique_per_query_mean': float(np.mean([len(np.unique(ids)) for ids in selected])),
                            'proposal_sha256': hashlib.sha256(proposals.tobytes()).hexdigest(),
                            'context_sha256': hashlib.sha256(contexts.tobytes()).hexdigest(),
                            'uniform_sha256': hashlib.sha256(uniforms.tobytes()).hexdigest()}
        return {'base_rows': base_rows, 'aux_rows': aux_rows, 'branches': branches, 'aux_anchors': anchors,
                'positive': np.asarray(positives), 'negative': np.asarray(negatives), 'counts': np.asarray(counts),
                'hard_fallback_mask': np.asarray(fallback), 'original_hard_pool_size': np.asarray(original_sizes),
                'hard_fallbacks': sum(fallback), 'different_witness_hard_count': different_witness}

    def update(self, step):
        super().update(step)
        with (self.root / 'mining.jsonl').open('a') as handle:
            handle.write(json.dumps({'step': step, **self.last_mining}) + '\n')

    def fit(self, step):
        super().fit(step)
        if step in (0, 10000):
            self.model.eval()
            with torch.no_grad():
                anchors = self.tensor([row['anchors'][0] for row in self.metadata['k1_panel']])
                encoded = self.model.encode(anchors, self.relations[None, :].expand(32, -1))
                candidates = self.tensor(self.metadata['candidate_ids'])
                scores = [self.model.score(encoded, ids[None, :]).cpu().numpy() for ids in candidates.split(2048)]
                atomic_savez(self.root / f'k1/step-{step:06d}.npz', raw=np.concatenate(scores, axis=1), empty=np.zeros(32, dtype=bool))
            self.model.train()
        if self.mining_audit:
            atomic_savez(self.root / f'mining-audits/through-{step:06d}.npz',
                         **{key: np.stack([row[key] for row in self.mining_audit]) for key in self.mining_audit[0]})
            self.mining_audit.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--bank', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--negative-config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    ModelHardPilot(args).run()


if __name__ == '__main__':
    main()
