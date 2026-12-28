"""Bounded three-arm workstation diagnostic with immutable source and score receipts."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, read_json, sha, write_json
from compositional_gda.data import PreparedData, QueryIndex
from compositional_gda.intersection_model import IntersectionGeometrE, OPERATOR


def load_bank(path, data):
    bank = read_json(path)
    expected = bank.pop('identity_sha256')
    if canonical_sha(bank) != expected:
        raise ValueError('Query-bank canonical identity mismatch')
    bank['identity_sha256'] = expected
    if bank['prepared_identity_sha256'] != data.identity_sha256 or bank['prepared_files'] != data.file_digests:
        raise ValueError('Query bank prepared input differs')
    if bank['source_sha256'] != sha(Path(__file__).with_name('intersection_queries.py')):
        raise ValueError('Query-index source changed since bank creation')
    if bank['query_count'] != 128 or bank['strict_subset_count'] != 64:
        raise ValueError('Unexpected diagnostic query bank')
    return bank


def evaluation_metadata(data, bank):
    diseases, rows = data.validation_panel(32)
    panel = []
    for disease in diseases:
        panel.append({'disease': disease, 'anchors': sorted(set(data.entities[p] for p in data.profiles[disease])),
                      'association_answers': sorted(set(data.entities[g] for g, d in rows if d == disease))})
    return {'candidate_ids': [data.entities[g] for g in data.candidates],
            'bank': bank['queries'], 'contrast': bank['evaluation_only_no_shared_answer_contrasts'],
            'panel': panel, 'relations': data.relation_ids('inverse'), 'gamma': 20.0, 'alpha': 0.2, 'dim': 100,
            'panel_sha256': canonical_sha({'diseases': diseases, 'rows': rows}),
            'profile_policy': 'unique phenotypes only in this new diagnostic',
            'strict_empty': 'force tied ranks after calibration; abstention retrieval credit zero',
            'gap': 'intersection gap before downstream projection; centers/offsets are final carriers'}


def sample_rows(rng, values, count):
    values = np.asarray(values, dtype=np.int64)
    if not len(values):
        raise ValueError('Empty nonanswer pool')
    return values[(rng.random(count) * len(values)).astype(np.int64)]


class Pilot:
    """Keep common training streams equal while changing the dedicated auxiliary expression."""

    def __init__(self, args):
        self.root = Path(args.output)
        if self.root.exists():
            raise FileExistsError(self.root)
        self.root.mkdir(parents=True)
        self.config = read_json(args.config)
        if self.config['steps'] != 10000 or self.config['mode'] not in ('path', 'gene', 'shared'):
            raise ValueError('Only the reviewed three-arm10000-update design is supported')
        expected = {'seed': 0, 'dim': 100, 'gamma': 20., 'alpha': .2, 'learning_rate': .0001,
                    'membership': 'disabled', 'answers': 'point', 'base_slots': 96, 'aux_slots': 32,
                    'negative_count': 32, 'uniform_aux_negatives': 16, 'context_hard_aux_negatives': 16,
                    'pair_count': 128, 'pair_seed': 117, 'strict_pair_count': 64, 'gap_coefficient': 1.,
                    'checkpoint_every': 1000, 'selection': 'fixed final10000', 'validation_diseases': 32,
                    'gap_reduction': 'coordinate sum then mean auxiliary32',
                    'empty_semantics': 'exact flag propagated; strict abstain after calibration; carrier relaxed only'}
        if set(self.config) != set(expected) | {'mode', 'steps'} or any(self.config[k] != v for k, v in expected.items()):
            raise ValueError('Configuration differs from reviewed bounded design')
        self.mode = self.config['mode']
        self.data = PreparedData(args.data)
        self.bank = load_bank(args.bank, self.data)
        self.index = QueryIndex(self.data.triples, self.data.num_entities)
        self.metadata = evaluation_metadata(self.data, self.bank)
        self.device = torch.device(args.device)
        torch.set_num_threads(4)
        torch.manual_seed(0)
        np.random.seed(0)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(0)
        self.model = IntersectionGeometrE(self.data.num_entities, self.data.num_relations, 100, 20.,
                                         alpha=.2, membership_mode='disabled').to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        self.rng = {name: np.random.default_rng(seed) for name, seed in
                    (('base_queries', 900), ('base_values', 901), ('aux_queries', 902), ('aux_values', 903))}
        self.relations = torch.tensor(self.metadata['relations'], device=self.device)
        self.all_entities = np.arange(self.data.num_entities, dtype=np.int64)
        self.gene_pool = np.asarray(self.bank['gene_pool'], dtype=np.int64)
        self.disease_pool = np.asarray(self.bank['disease_pool'], dtype=np.int64)
        self.base_answers = [self.index.answer_set(i) for i in range(len(self.index))]
        self.base_pools = {}
        self.identity = {'config': self.config, 'operator': OPERATOR,
                         'data_path': str(Path(args.data).resolve()), 'bank_path': str(Path(args.bank).resolve()),
                         'evaluation_sha256': canonical_sha(self.metadata),
                         'prepared_identity_sha256': self.data.identity_sha256,
                         'bank_sha256': sha(args.bank), 'bank_identity_sha256': self.bank['identity_sha256'],
                         'sources': {name: sha(Path(__file__).with_name(name)) for name in
                                     ('intersection_train.py', 'intersection_model.py', 'intersection_queries.py', 'models.py', 'data.py', 'common.py')},
                         'versions': {'torch': torch.__version__, 'numpy': np.__version__},
                         'initialization_sha256': self.state_hash(),
                         'base_sampling': 'uniform onehop query,96slots, uniform positive/fullanswer rejection typed negatives32',
                         'aux_sampling': 'uniform pair128,32slots, fullanswer positive;16uniform+16context-hard with replacement',
                         'selection': 'fixed final10000; no checkpoint selection'}
        self.identity_sha256 = canonical_sha(self.identity)
        write_json(self.root / 'identity.json', self.identity)
        write_json(self.root / 'evaluation.json', self.metadata)
        write_json(self.root / 'bank.json', self.bank)
        self.audit = []
        self.started = time.monotonic()

    def state_hash(self):
        digest = hashlib.sha256()
        for name, value in self.model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def base_negative(self, query):
        relation = int(self.index.relations[query])
        names = self.data.relations
        if relation == names['inverse:associated_with']:
            pool = self.gene_pool
        elif relation in (names['associated_with'], names['inverse:has_symptom']):
            pool = self.disease_pool
        else:
            pool = self.all_entities
        answers = self.base_answers[query]
        accepted = []
        for attempt in range(1000):
            proposals = sample_rows(self.rng['base_values'], pool, 64)
            accepted.extend(proposals[~np.isin(proposals, answers)].tolist())
            if len(accepted) >= 32:
                return np.asarray(accepted[:32], dtype=np.int64)
        raise ValueError('Base negative rejection failed after1000 draws')

    def batch(self):
        base_rows = (self.rng['base_queries'].random(96) * len(self.index)).astype(np.int64)
        aux_rows = (self.rng['aux_queries'].random(32) * 128).astype(np.int64)
        branches = (self.rng['aux_queries'].random(32) * 2).astype(np.int64)
        positive, negative, counts, fallbacks = [], [], [], 0
        for query in base_rows:
            answers = self.base_answers[query]
            positive.append(sample_rows(self.rng['base_values'], answers, 1)[0])
            negative.append(self.base_negative(query))
            counts.append(len(answers))
        aux_anchors = []
        hard_support = []
        fallback_mask, original_hard_sizes = [], []
        for row, branch in zip(aux_rows, branches):
            record = self.bank['queries'][row]
            aux_anchors.append(record['anchors'])
            if self.mode == 'path':
                answers = record['branch_gene_answers'][branch]
                hard = record['branch_hard_pools'][branch]
            else:
                answers = record[self.mode + '_answers']
                hard = record[self.mode + '_hard_pool']
            pool = self.gene_pool[~np.isin(self.gene_pool, answers)]
            if set(hard) & set(answers):
                raise ValueError('Context-hard proposal contains a complete known answer')
            original_hard_sizes.append(len(hard))
            fallback_mask.append(not len(hard))
            if not len(hard):
                hard = pool
                fallbacks += 1
            positive.append(sample_rows(self.rng['aux_values'], answers, 1)[0])
            neg = np.concatenate((sample_rows(self.rng['aux_values'], pool, 16),
                                  sample_rows(self.rng['aux_values'], hard, 16)))
            negative.append(neg)
            counts.append(len(answers))
            hard_support.append(np.isin(neg[16:], record['different_witness_hard_pool']).sum())
        return {'base_rows': base_rows, 'aux_rows': aux_rows, 'branches': branches,
                'aux_anchors': np.asarray(aux_anchors), 'positive': np.asarray(positive),
                'negative': np.asarray(negative), 'counts': np.asarray(counts),
                'hard_fallback_mask': np.asarray(fallback_mask), 'original_hard_pool_size': np.asarray(original_hard_sizes),
                'hard_fallbacks': fallbacks, 'different_witness_hard_count': int(sum(hard_support))}

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device)

    def update(self, step):
        started = time.monotonic()
        batch = self.batch()
        rows = batch['base_rows']
        base = self.model.encode(self.tensor(self.index.heads[rows]), self.tensor(self.index.relations[rows, None]))
        aux_anchors = self.tensor(batch['aux_anchors'])
        if self.mode == 'path':
            anchors = aux_anchors[torch.arange(32, device=self.device), self.tensor(batch['branches'])]
            aux = self.model.encode(anchors, self.relations[None, :].expand(32, -1))
            gap_loss = torch.zeros((), device=self.device)
            empty_fraction = max_gap = 0.
            owner_lower = owner_upper = 0.
        else:
            query = self.model.conjunction(aux_anchors, self.relations, self.mode)
            aux = query['center'], query['offset']
            gap_loss = query['gap'].sum(-1).mean()
            empty_fraction = float(query['empty'].float().mean().detach())
            max_gap = float(query['gap'].max(-1).values.mean().detach())
            owner_lower = float((query['lower_owner'] == 0).float().mean().detach())
            owner_upper = float((query['upper_owner'] == 0).float().mean().detach())
        encoded = tuple(torch.cat((base[i], aux[i]), 0) for i in (0, 1))
        positive = self.model.score(encoded, self.tensor(batch['positive'][:, None]))[:, 0]
        negative = self.model.score(encoded, self.tensor(batch['negative']), negative=True)
        weights = torch.sqrt(1 / torch.tensor((4 + batch['counts']).tolist(), dtype=torch.float32, device=self.device))
        positive_loss = -(weights * F.logsigmoid(positive)).sum() / weights.sum()
        negative_loss = -(weights * F.logsigmoid(-negative).mean(-1)).sum() / weights.sum()
        logistic = (positive_loss + negative_loss) / 2
        loss = logistic + gap_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training objective')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.linalg.vector_norm(torch.stack([parameter.grad.norm() for parameter in self.model.parameters() if parameter.grad is not None]))
        if not bool(torch.isfinite(gradient_norm)):
            raise FloatingPointError('Nonfinite gradient norm before optimizer update')
        self.optimizer.step()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        audit = {key: batch[key] for key in ('base_rows', 'aux_rows', 'branches', 'positive', 'negative', 'hard_fallback_mask', 'original_hard_pool_size')}
        self.audit.append(audit)
        record = {'step': step, 'loss': float(loss.detach()), 'positive_loss': float(positive_loss.detach()),
                  'negative_loss': float(negative_loss.detach()),
                  'base_effective_weight_fraction': float((weights[:96].sum() / weights.sum()).detach()),
                  'aux_effective_weight_fraction': float((weights[96:].sum() / weights.sum()).detach()), 'logistic_loss': float(logistic.detach()),
                  'gradient_norm': float(gradient_norm.detach()), 'gap_loss': float(gap_loss.detach()), 'gap_logistic_ratio': float((gap_loss / logistic.clamp_min(1e-12)).detach()),
                  'aux_empty_fraction': empty_fraction, 'mean_aux_max_coordinate_gap': max_gap,
                  'lower_endpoint_branch0_fraction': owner_lower, 'upper_endpoint_branch0_fraction': owner_upper,
                  'hard_fallbacks': batch['hard_fallbacks'], 'different_witness_hard_count': batch['different_witness_hard_count'],
                  'update_seconds': time.monotonic() - started,
                  'base_query_sha256': hashlib.sha256(batch['base_rows'].tobytes()).hexdigest(),
                  'aux_query_sha256': hashlib.sha256(batch['aux_rows'].tobytes() + batch['branches'].tobytes()).hexdigest()}
        with (self.root / 'train.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        if step == 1 or step % 250 == 0:
            print(json.dumps(record), flush=True)

    def fit(self, step):
        self.model.eval()
        arrays = {}
        candidates = self.tensor(self.metadata['candidate_ids'])
        with torch.no_grad():
            for split in ('bank', 'contrast', 'panel'):
                for mode in ('bma', 'gene', 'shared'):
                    raw, empties, centers, offsets, gaps = [], [], [], [], []
                    for record in self.metadata[split]:
                        scores, query = self.model.readout(self.tensor(record['anchors']), self.relations, candidates, mode)
                        raw.append(scores.cpu().numpy())
                        empties.append(False if query is None else bool(query['empty'][0]))
                        if query is not None:
                            centers.append(query['center'][0].cpu().numpy())
                            offsets.append(query['offset'][0].cpu().numpy())
                            gaps.append(query['gap'][0].cpu().numpy())
                    prefix = split + '__' + mode + '__'
                    arrays[prefix + 'raw'] = np.asarray(raw)
                    arrays[prefix + 'empty'] = np.asarray(empties, dtype=bool)
                    if mode != 'bma':
                        arrays[prefix + 'center'] = np.asarray(centers)
                        arrays[prefix + 'offset'] = np.asarray(offsets)
                        arrays[prefix + 'gap'] = np.asarray(gaps)
        atomic_savez(self.root / f'fits/step-{step:06d}.npz', **arrays)
        atomic_torch_save(self.root / f'checkpoints/step-{step:06d}.pt',
                          {'state_dict': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                           'step': step, 'config': self.config, 'operator': OPERATOR,
                           'identity_sha256': self.identity_sha256,
                           'rng': {name: rng.bit_generator.state for name, rng in self.rng.items()},
                           'torch_rng': torch.get_rng_state()})
        if self.audit:
            atomic_savez(self.root / f'audits/through-{step:06d}.npz',
                         **{key: np.stack([row[key] for row in self.audit]).astype(np.int32) for key in self.audit[0]})
            self.audit.clear()
        write_json(self.root / 'health.json', {'step': step, 'elapsed_seconds': time.monotonic() - self.started,
                                             'state_sha256': self.state_hash()})
        self.model.train()
        print(json.dumps({'event': 'fit_complete', 'step': step}), flush=True)

    def run(self):
        self.fit(0)
        for step in range(1, 10001):
            self.update(step)
            if step % 1000 == 0:
                self.fit(step)
        files = {str(path.relative_to(self.root)): sha(path) for path in sorted(self.root.rglob('*')) if path.is_file()}
        write_json(self.root / 'COMPLETE.json', {'identity_sha256': self.identity_sha256, 'status': 'complete',
                                               'step': 10000, 'elapsed_seconds': time.monotonic() - self.started,
                                               'artifacts': files})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--bank', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    Pilot(args).run()


if __name__ == '__main__':
    main()
