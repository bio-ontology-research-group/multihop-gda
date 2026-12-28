"""Bounded training-only memorization diagnostic with paired negative pools.

Architectures and query/membership losses are imported unchanged. No validation
or test profile is scored and no checkpoint selection occurs. Each sampled
query defaults to one fixed positive; opt-in full_answers sampling resamples
a positive uniformly with an independent random generator; negatives exclude its complete training
answer set. Resume requires identical source, data, configuration and device.
"""
import argparse
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, installed_versions, read_json, sha, source_hashes, write_json
from compositional_gda.data import PreparedData
from compositional_gda.fit_diagnostics import build_sample, environment, filtered_ranks, sample_sha256, score_matrix, summarize
from compositional_gda.models import build_model, query_loss
from compositional_gda.train import Run, acquire_lock, configure_numerics, resolve_config

STRUCTURES = ('1p_inverse_associated_with', '2p_inverse')
SAMPLE_SHA = 'a51d55cae2f66631f27365fdf8386cb19b271311531ed8fb5f09fcf2216ae777'
PAUSED = False


def request_pause(signum, frame):
    global PAUSED
    PAUSED = True


class DebugRun:
    """One immutable finite-positive experiment and its recoverable state."""

    rng_state = Run.rng_state
    restore_rng = Run.restore_rng
    log = Run.log
    path = Run.path

    def __init__(self, args):
        self.args = args
        raw = read_json(args.config)
        self.config, data_dir = resolve_config(raw['model'], args.config)
        self.debug = raw['debug']
        required = {'negative_pool', 'queries_per_structure', 'sample_seed', 'expect_sample_sha256', 'fit_every'}
        if not required <= set(self.debug) or set(self.debug) - required - {'positive_sampling'}:
            raise ValueError(f'debug configuration keys must be {sorted(required)}')
        self.positive_sampling = self.debug.get('positive_sampling', 'fixed')
        if self.positive_sampling not in ('fixed', 'full_answers'):
            raise ValueError('positive_sampling must be fixed or full_answers')
        if self.debug['negative_pool'] not in ('all_entities', 'candidate_genes'):
            raise ValueError('negative_pool must be all_entities or candidate_genes')
        if self.config['auxiliary'] is not None or self.config['batch_size'] % 2:
            raise ValueError('Diagnostic needs auxiliary=null and an even batch_size')
        for key in ('queries_per_structure', 'fit_every'):
            if type(self.debug[key]) is not int or self.debug[key] <= 0:
                raise ValueError(f'{key} must be a positive integer')
        self.run_dir = args.run_dir
        self.device = torch.device(args.device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.numerics = configure_numerics(self.config, self.device)
        self.data = PreparedData(data_dir)
        self.arrays, metadata, checks = build_sample(self.data, self.debug['queries_per_structure'], self.debug['sample_seed'])
        self.sample_sha = sample_sha256(self.arrays, self.data, self.debug['queries_per_structure'], self.debug['sample_seed'])
        if self.sample_sha != self.debug['expect_sample_sha256']:
            raise ValueError(f'Sample differs: {self.sample_sha}')
        self.identity = {'format': 'compositional-gda-debug/1', 'model': self.config, 'debug': self.debug,
                         'data': {'identity_sha256': self.data.identity_sha256, 'files': self.data.file_digests},
                         'source': {**source_hashes(), 'debug_train.py': sha(__file__),
                                    'fit_diagnostics.py': sha(Path(__file__).with_name('fit_diagnostics.py'))},
                         'sample_sha256': self.sample_sha, 'structures': STRUCTURES,
                         'metadata': {name: metadata[name] for name in STRUCTURES}, 'checks': checks,
                         'versions': installed_versions(), 'device_type': self.device.type, 'numerics': self.numerics,
                         'device_name': environment(self.device).get('device_name'),
                         'protocol': {'fixed_positive_per_query': self.positive_sampling == 'fixed', 'filter': 'complete training answer union',
                                      'mix': 'equal 1p_inverse_associated_with and 2p_inverse',
                                      'loss': 'unchanged query_loss plus unchanged membership once per update',
                                      'selection': 'none; fixed final step', 'interpretation_threshold': {'hits@10': 0.9, 'mrr': 0.5},
                                      'scope': 'training memorization only; no scientific performance claim'}}
        self.identity_sha256 = canonical_sha(self.identity)
        seed = self.config['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model = build_model(self.config, self.data.num_entities, self.data.num_relations).to(self.device)
        self.parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.config['learning_rate'])
        self.negative_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(900,)))
        self.positive_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(901,)))
        self.target_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(902,)))
        self.gene_ids = self.arrays[f'{STRUCTURES[0]}_candidates']
        self.is_gene = np.zeros(self.data.num_entities, dtype=bool)
        self.is_gene[self.gene_ids] = True
        self.negative_types = np.full(self.data.num_entities, 3, dtype=np.int8)
        self.negative_types[self.arrays['1p_associated_with_candidates']] = 1
        self.negative_types[self.arrays['1p_has_symptom_candidates']] = 2
        self.negative_types[self.gene_ids] = 0
        self.pool = np.arange(self.data.num_entities) if self.debug['negative_pool'] == 'all_entities' else self.gene_ids
        self.known_answers = {}
        for name in STRUCTURES:
            a = self.arrays
            answers = []
            for row in range(len(a[f'{name}_anchors'])):
                columns = a[f'{name}_answer_columns'][a[f'{name}_answer_offsets'][row]:a[f'{name}_answer_offsets'][row + 1]]
                known = a[f'{name}_candidates'][columns]
                if len(known) >= len(self.pool) and np.isin(self.pool, known).all():
                    raise ValueError('Negative pool exhausted by known answers')
                answers.append(known)
            self.known_answers[name] = answers
        self.exposures = {name: np.zeros(len(self.arrays[f'{name}_answer_columns']), dtype=np.int64) for name in STRUCTURES}
        self.curve = []
        self.artifacts = {}
        self.last = 0
        self.elapsed_before = 0.0
        self.started = time.monotonic()

    def batch(self, name):
        a = self.arrays
        positions = self.positive_rng.integers(len(a[f'{name}_anchors']), size=self.config['batch_size'] // 2)
        positives = a[f'{name}_positives'][positions].copy()
        if self.positive_sampling == 'full_answers':
            positives = np.array([self.target_rng.choice(self.known_answers[name][row]) for row in positions], dtype=np.int64)
        for row, target in zip(positions, positives):
            start = a[f'{name}_answer_offsets'][row]
            known = self.known_answers[name][row]
            self.exposures[name][start + int(np.flatnonzero(known == target)[0])] += 1
        self.batch_positions = positions
        self.batch_fixed_positives = a[f'{name}_positives'][positions]
        negatives = []
        counts = []
        for row in positions:
            answers = self.known_answers[name][row]
            counts.append(len(answers))
            accepted = []
            size = 0
            while size < self.config['negative_sample_size']:
                draw = self.negative_rng.choice(self.pool, size=2 * self.config['negative_sample_size'])
                draw = draw[~np.isin(draw, answers)]
                accepted.append(draw)
                size += len(draw)
            negatives.append(np.concatenate(accepted)[:self.config['negative_sample_size']])
        negative = np.asarray(negatives)
        values = (a[f'{name}_anchors'][positions], np.broadcast_to(a[f'{name}_path'], (len(positions), len(a[f'{name}_path']))).copy(),
                  positives, negative, np.sqrt(1 / (4 + np.asarray(counts))).astype(np.float32))
        return [torch.as_tensor(value, device=self.device) for value in values], float(self.is_gene[negative].mean()), np.bincount(self.negative_types[negative].ravel(), minlength=4).tolist()

    def train_step(self, step):
        tic = time.monotonic()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        parts = []
        positive_stream = hashlib.sha256()
        position_stream = hashlib.sha256()
        negative_stream = hashlib.sha256()
        fixed_stream = hashlib.sha256()
        groups = {}
        for name in STRUCTURES:
            (anchors, relations, positives, negatives, weights), fraction, type_counts = self.batch(name)
            for values in (anchors, positives):
                positive_stream.update(values.detach().cpu().numpy().astype(np.int64).tobytes())
            position_stream.update(self.batch_positions.astype(np.int64).tobytes())
            negative_stream.update(negatives.detach().cpu().numpy().astype(np.int64).tobytes())
            for values in (anchors.detach().cpu().numpy(), self.batch_fixed_positives):
                fixed_stream.update(values.astype(np.int64).tobytes())
            query = self.model.encode(anchors, relations)
            positive = self.model.score(query, positives[:, None]).squeeze(1)
            negative = self.model.score(query, negatives, negative=True)
            parts.append((positive, negative, weights))
            with torch.no_grad():
                group_loss, pos_loss, neg_loss = query_loss(positive, negative, weights)
                ranking_positive = self.model.score(query, positives[:, None], negative=True).squeeze(1)
                gene_mask = self.is_gene[negatives.detach().cpu().numpy()]
                margins = ranking_positive[:, None] - negative
                groups[name] = {'query_loss': float(group_loss), 'positive_loss': float(pos_loss), 'negative_loss': float(neg_loss),
                                'negative_gene_fraction': fraction, 'negative_type_counts_gene_disease_hp_other': type_counts, 'negative_count': int(negative.numel()),
                                'mean_ranking_margin': float(margins.mean()), 'positive_training_score': float(positive.mean()), 'positive_ranking_score': float(ranking_positive.mean()),
                                'negative_score': float(negative.mean()), 'weight_sum': float(weights.sum()),
                                'gene_negative_margin': float(margins[torch.as_tensor(gene_mask, device=self.device)].mean()) if gene_mask.any() else None}
        loss, positive_loss, negative_loss = query_loss(*(torch.cat([part[index] for part in parts]) for index in range(3)))
        auxiliary = self.model.auxiliary_losses()
        record = {'event': 'train', 'step': step, 'groups': groups, 'query_loss': float(loss),
                  'positive_loss': float(positive_loss), 'negative_loss': float(negative_loss),
                  'positive_stream_sha256': positive_stream.hexdigest(),
                  'query_position_stream_sha256': position_stream.hexdigest(),
                  'negative_stream_sha256': negative_stream.hexdigest(),
                  'fixed_positive_stream_sha256': fixed_stream.hexdigest()}
        for name, value in auxiliary.items():
            gradients = torch.autograd.grad(value, self.parameters, retain_graph=True, allow_unused=True)
            record[f'{name}_loss'] = float(value)
            record[f'{name}_gradient_norm'] = float(torch.sqrt(sum((g.double() ** 2).sum() for g in gradients if g is not None)))
        total = loss + sum(auxiliary.values()) if auxiliary else loss
        if not torch.isfinite(total):
            raise FloatingPointError(f'Nonfinite loss at {step}')
        total.backward()
        norm = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in self.parameters if p.grad is not None))
        if not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite gradient at {step}')
        self.optimizer.step()
        record.update(loss=float(total), gradient_norm=float(norm), seconds=time.monotonic() - tic)
        self.log(record)

    def fit(self, step):
        self.model.eval()
        scores = {}
        ranks = {}
        metrics = {}
        for name in STRUCTURES:
            a = self.arrays
            matrix = score_matrix(self.model, a[f'{name}_anchors'], a[f'{name}_path'], a[f'{name}_candidates'], self.device,
                                  self.config['query_chunk'], self.config['score_chunk_elements'], self.config['dim'])
            scores[f'{name}_scores'] = matrix
            if self.positive_sampling == 'full_answers':
                scores[f'{name}_answer_exposures'] = self.exposures[name].copy()
            rank, pool = filtered_ranks(matrix, a[f'{name}_positive_columns'], a[f'{name}_answer_offsets'], a[f'{name}_answer_columns'])
            ranks[f'{name}_ranks'], ranks[f'{name}_filtered_pool'] = rank, pool
            metrics[name] = summarize(rank, pool)
        score_name = f'fit/step-{step:06d}-scores.npz'
        atomic_savez(self.path(score_name), **scores, **ranks)
        checkpoint = f'checkpoints/step-{step:06d}.pt'
        atomic_torch_save(self.path(checkpoint), {'step': step, 'identity_sha256': self.identity_sha256,
                                                'config': self.config, 'model': self.model.state_dict()})
        self.artifacts[score_name] = sha(self.path(score_name))
        self.artifacts[checkpoint] = sha(self.path(checkpoint))
        entry = {'event': 'fit', 'step': step, 'metrics': metrics, 'diagnostics': self.model.diagnostics()}
        if self.positive_sampling == 'full_answers':
            entry['exposures'] = {name: {'draws': int(counts.sum()), 'distinct_answer_pairs': int(np.count_nonzero(counts)), 'total_answer_pairs': int(len(counts)), 'minimum': int(counts.min()), 'maximum': int(counts.max())} for name, counts in self.exposures.items()}
        self.curve.append(entry)
        self.log(entry)
        write_json(self.path('curve.json'), self.curve)

    def save(self):
        atomic_torch_save(self.path('resume.pt'), {'identity_sha256': self.identity_sha256, 'step': self.last,
                          'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(), 'rng': self.rng_state(),
                          'negative_rng': self.negative_rng.bit_generator.state, 'positive_rng': self.positive_rng.bit_generator.state,
                          'target_rng': self.target_rng.bit_generator.state, 'exposures': self.exposures,
                          'curve': self.curve, 'artifacts': self.artifacts,
                          'elapsed_seconds': self.elapsed_before + time.monotonic() - self.started})
        atomic_savez(self.path('exposure-counts.npz'), **self.exposures)
        write_json(self.path('progress.json'), {'step': self.last, 'identity_sha256': self.identity_sha256,
                                               'fit_steps': [entry['step'] for entry in self.curve]})

    def execute(self):
        if self.path('identity.json').exists():
            if read_json(self.path('identity.json')) != json.loads(json.dumps(self.identity)):
                raise ValueError('Identity differs; choose a new output directory')
        else:
            if any(path.name != '.lock' for path in self.run_dir.iterdir()):
                raise ValueError('Output directory already contains unrecognized artifacts')
            write_json(self.path('identity.json'), self.identity)
            atomic_savez(self.path('sample.npz'), **self.arrays)
            write_json(self.path('provenance.json'), {'identity_sha256': self.identity_sha256, 'environment': environment(self.device)})
        if self.path('COMPLETE.json').exists():
            completed = read_json(self.path('COMPLETE.json'))
            if completed['identity_sha256'] != self.identity_sha256:
                raise ValueError('Completion identity differs')
            for name, digest in completed['files'].items():
                if sha(self.path(name)) != digest:
                    raise ValueError(f'Artifact changed: {name}')
            return 0
        if self.path('resume.pt').exists():
            state = torch.load(self.path('resume.pt'), map_location='cpu', weights_only=False)
            if state['identity_sha256'] != self.identity_sha256:
                raise ValueError('Resume identity differs')
            self.model.load_state_dict(state['model'])
            self.optimizer.load_state_dict(state['optimizer'])
            self.restore_rng(state['rng'])
            self.negative_rng.bit_generator.state = state['negative_rng']
            self.positive_rng.bit_generator.state = state['positive_rng']
            self.target_rng.bit_generator.state = state['target_rng']
            self.exposures = state['exposures']
            self.last, self.curve, self.artifacts = state['step'], state['curve'], state['artifacts']
            self.elapsed_before = state['elapsed_seconds']
            for name, digest in self.artifacts.items():
                if sha(self.path(name)) != digest:
                    raise ValueError(f'Artifact changed: {name}')
            lines = []
            for line in self.path('training.jsonl').read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry['step'] <= self.last:
                    lines.append(line)
            self.path('training.jsonl').write_text(''.join(line + '\n' for line in lines))
        elif self.path('training.jsonl').exists():
            raise ValueError('History exists without resume state; use a new directory')
        if not self.curve:
            self.fit(0)
            self.save()
        while self.last < self.config['steps']:
            if PAUSED or time.monotonic() - self.started >= self.args.deadline_seconds:
                self.save()
                return 75
            self.train_step(self.last + 1)
            self.last += 1
            if self.last % self.debug['fit_every'] == 0 or self.last == self.config['steps']:
                self.fit(self.last)
            if self.last % self.config['checkpoint_every_steps'] == 0 or self.last == self.config['steps']:
                self.save()
        files = {**self.artifacts, **{name: sha(self.path(name)) for name in ('sample.npz', 'identity.json', 'curve.json', 'provenance.json', 'training.jsonl', 'resume.pt', 'exposure-counts.npz')}}
        write_json(self.path('COMPLETE.json'), {'identity_sha256': self.identity_sha256, 'steps': self.last,
                                               'files': files, 'final': self.curve[-1], 'selection': 'none'})
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--deadline-seconds', type=float, default=10200)
    args = parser.parse_args()
    lock = acquire_lock(args.run_dir)
    if lock is None:
        return 3
    previous = {number: signal.signal(number, request_pause) for number in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        return DebugRun(args).execute()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        lock.close()


if __name__ == '__main__':
    sys.exit(main())
