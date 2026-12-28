"""Matched source-target ontology pilot with fixed budgets and saved readouts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.axiom_model import OPERATOR, RecursiveGeometrE
from compositional_gda.axiom_queries import shape
from compositional_gda.models import query_loss


class Sampler:
    """Keep all paired draws independent of model mode and evaluation."""
    def __init__(self, bank, pools):
        self.bank, self.pools = bank, pools
        self.rng = {name: np.random.default_rng(seed) for name, seed in
                    (('base_query', 901), ('base_value', 902), ('aux_query', 903), ('aux_value', 904))}
        self.genes = np.asarray(bank['gene_ids'])
        self.base_exposures = np.zeros(len(bank['base_queries']), dtype=np.int64)
        self.aux_exposures = np.zeros(len(bank['pairs']), dtype=np.int64)
        self.positive_exposures = {str(i): {str(value): 0 for value in row['positive_ids']}
                                   for i, row in enumerate(bank['pairs'])}

    def base_negative(self, row):
        accepted = []
        for attempt in range(10000):
            rng = self.rng['base_value']
            drawn = (rng.choice(self.genes, size=64, replace=True) if row['negative_pool'] == 'gene'
                     else rng.integers(self.bank['original_graph_entity_count'], size=64))
            accepted.extend(drawn[~np.isin(drawn, row['answers'])].tolist())
            if len(accepted) >= 32:
                return accepted[:32]
        raise ValueError('Base contrast rejection exceeded bounded attempts')

    def draw(self):
        base_ids = self.rng['base_query'].integers(len(self.bank['base_queries']), size=96)
        aux_ids = self.rng['aux_query'].integers(len(self.bank['pairs']), size=32)
        positive, negative = [], []
        for index in base_ids:
            row = self.bank['base_queries'][int(index)]
            positive.append(row['answers'][int(self.rng['base_value'].integers(len(row['answers'])))])
            negative.append(self.base_negative(row))
        for index in aux_ids:
            row = self.bank['pairs'][int(index)]
            value = row['positive_ids'][int(self.rng['aux_value'].integers(len(row['positive_ids']))) ]
            positive.append(value)
            negative.append(self.rng['aux_value'].choice(self.pools[f'pair_{int(index):02d}'], size=32, replace=True))
            self.positive_exposures[str(int(index))][str(value)] += 1
        np.add.at(self.base_exposures, base_ids, 1)
        np.add.at(self.aux_exposures, aux_ids, 1)
        return base_ids, aux_ids, np.asarray(positive, dtype=np.int64), np.asarray(negative, dtype=np.int64)


class Pilot:
    def __init__(self, config_path, output):
        self.config = read_json(config_path)
        self.output = Path(output)
        self.lock = open(self.output / 'writer.lock', 'a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.started = time.monotonic()
        self.stop_requested = False
        for value in (signal.SIGINT, signal.SIGTERM):
            signal.signal(value, self.stop)
        config = self.config
        if (config['mode'] not in ('control', 'complex') or config['updates'] != 6000
                or config['fit_every'] != 1000 or config['maximum_seconds'] > 550):
            raise ValueError('Pilot differs from reviewed fixed budget')
        for name, digest in config['source_hashes'].items():
            if sha(Path(__file__).with_name(name)) != digest:
                raise ValueError('Frozen source changed: ' + name)
        directory = Path(config['bank'])
        self.complete = read_json(directory / 'COMPLETE.json')
        if sha(directory / 'COMPLETE.json') != config['bank_complete_sha256']:
            raise ValueError('Bank identity differs')
        for name, digest in self.complete['files'].items():
            if sha(directory / name) != digest:
                raise ValueError('Bank artifact changed: ' + name)
        self.bank = read_json(directory / 'bank.json')
        for name, digest in self.bank['source_hashes'].items():
            if sha(Path(__file__).with_name(name)) != digest:
                raise ValueError('Bank compiler/model source differs: ' + name)
        self.pools = dict(np.load(directory / 'negative-pools.npz', allow_pickle=False))
        if not torch.cuda.is_available():
            raise RuntimeError('Authorized CUDA workstation device is required')
        torch.set_num_threads(1)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        self.device = torch.device('cuda:0')
        self.model = RecursiveGeometrE(self.bank['num_entities'], self.bank['num_relations'], 100, 20,
                                     alpha=.2, answer_embedding=False, membership_mode='disabled').to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        self.sampler = Sampler(self.bank, self.pools)
        self.identity = {'format': 'source-paired-ontology-pilot-v1', 'config': config,
                         'bank_complete_sha256': sha(directory / 'COMPLETE.json'), 'operator': OPERATOR,
                         'mode': config['mode'], 'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                         'parameters': sum(p.numel() for p in self.model.parameters()),
                         'loss': '.75 weighted graph1p + .25(weighted ontology logistic + mean gap)',
                         'auxiliary_weights': 'same source asserted cardinality in both arms',
                         'negative_policy': 'paired uniform replacement from shared licensed-mask complement',
                         'selection': 'none; fixed6000 primary', 'resume': 'not implemented; recovery is fresh isolated run only'}
        self.identity_sha = canonical_sha(self.identity)
        self.artifacts, self.curve, self.pending = {}, [], []
        self.step = 0
        write_json(self.output / 'identity.json', self.identity)
        self.log = self.output / 'training.jsonl'

    def stop(self, signum, frame):
        self.stop_requested = True

    def checkpoint(self):
        path = self.output / 'checkpoints' / f'step-{self.step:06d}.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save({'identity_sha256': self.identity_sha, 'step': self.step, 'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'rng': {name: value.bit_generator.state for name, value in self.sampler.rng.items()},
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                    'python_rng': random.getstate(), 'numpy_global_rng': np.random.get_state(),
                    'base_exposures': self.sampler.base_exposures, 'aux_exposures': self.sampler.aux_exposures,
                    'positive_exposures': self.sampler.positive_exposures}, path)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)

    def flush(self):
        if not self.pending:
            return
        first, last = self.pending[0][0], self.pending[-1][0]
        directory = self.output / 'audits'
        directory.mkdir(exist_ok=True)
        path = directory / f'step-{first:06d}-{last:06d}.npz'
        atomic_savez(path, steps=np.asarray([row[0] for row in self.pending]),
                     base_queries=np.stack([row[1] for row in self.pending]),
                     aux_queries=np.stack([row[2] for row in self.pending]),
                     positive=np.stack([row[3] for row in self.pending]),
                     negative=np.stack([row[4] for row in self.pending]))
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.pending = []

    def update(self):
        before = time.monotonic()
        base_ids, aux_ids, positive, negative = self.sampler.draw()
        device = self.device
        self.optimizer.zero_grad(set_to_none=True)
        rows = [self.bank['base_queries'][int(i)] for i in base_ids]
        query = self.model.encode(torch.as_tensor([row['anchor'] for row in rows], device=device),
                                  torch.as_tensor([[row['relation']] for row in rows], device=device))
        pos = self.model.score(query, torch.as_tensor(positive[:96], device=device)[:, None])[:, 0]
        neg = self.model.score(query, torch.as_tensor(negative[:96], device=device), negative=True)
        weights = torch.as_tensor([row['weight'] for row in rows], device=device)
        base_loss, _, _ = query_loss(pos, neg, weights)
        selected = [self.bank['pairs'][int(i)] for i in aux_ids]
        field = self.config['mode'] + '_numeric_ast'
        groups = {}
        for index, row in enumerate(selected):
            groups.setdefault(shape(row[field]), []).append(index)
        positives, negatives, weights_aux, gaps = [], [], [], []
        empty = 0
        for positions in groups.values():
            query = self.model.encode_queries([selected[i][field] for i in positions])
            positives.append(self.model.carrier_score(query, torch.as_tensor([positive[96 + i] for i in positions], device=device)[:, None])[:, 0])
            negatives.append(self.model.carrier_score(query, torch.as_tensor(negative[[96 + i for i in positions]], device=device), negative=True))
            weights_aux.append(torch.as_tensor([selected[i]['source_cardinality_weight'] for i in positions], device=device))
            gaps.append(query['gap'])
            empty += int(query['empty'].sum())
        aux_loss, _, _ = query_loss(torch.cat(positives), torch.cat(negatives), torch.cat(weights_aux))
        gap = torch.cat(gaps).mean()
        loss = .75 * base_loss + .25 * (aux_loss + gap)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite pilot loss')
        loss.backward()
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in self.model.parameters() if p.grad is not None]))
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite raw gradient')
        self.optimizer.step()
        torch.cuda.synchronize()
        self.step += 1
        self.pending.append((self.step, base_ids, aux_ids, positive, negative))
        record = {'step': self.step, 'seconds': time.monotonic() - before,
                  'loss': float(loss.detach()), 'base_weighted_loss': .75 * float(base_loss.detach()),
                  'aux_weighted_logistic_loss': .25 * float(aux_loss.detach()), 'weighted_gap_loss': .25 * float(gap.detach()),
                  'gap_logistic_ratio': float(gap.detach()) / max(float(aux_loss.detach()), 1e-30),
                  'raw_gradient_norm': float(norm), 'empty_auxiliary_queries': empty,
                  'base_weight_sum': float(weights.sum()), 'aux_weight_sum': float(torch.cat(weights_aux).sum())}
        with self.log.open('a') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        if len(self.pending) == 250:
            self.flush()
        if self.step % 100 == 0:
            print(json.dumps({'step': self.step, 'loss': record['loss'], 'elapsed_seconds': time.monotonic() - self.started}), flush=True)

    def fit(self):
        before = time.monotonic()
        class_ids = torch.as_tensor(self.bank['class_ids'], device=self.device)
        arrays = {}
        with torch.no_grad():
            for view in ('control', 'complex'):
                scores, flags = [], []
                for row in self.bank['pairs']:
                    query = self.model.encode_queries([row[view + '_numeric_ast']])
                    pieces = [self.model.carrier_score(query, ids[None, :])[0].cpu().numpy() for ids in class_ids.split(4096)]
                    scores.append(np.concatenate(pieces))
                    flags.append(bool(query['empty'][0]))
                arrays['class_' + view] = np.stack(scores)
                arrays['empty_' + view] = np.asarray(flags)
            genes = torch.as_tensor(self.bank['gene_ids'], device=self.device)
            clinical = self.bank['validation_bma']
            for direction in ('forward', 'inverse'):
                results = []
                for profile in clinical['profiles']:
                    anchors = torch.as_tensor(profile, device=self.device)
                    path = torch.as_tensor(clinical[direction + '_relations'], device=self.device)
                    chunks = []
                    if direction == 'inverse':
                        query = self.model.encode(anchors, path[None, :].expand(len(anchors), -1))
                        for ids in genes.split(2048):
                            scores = self.model.score(query, ids[None, :].expand(len(anchors), -1))
                            chunks.append(((scores.max(0).values + scores.mean(0)) / 2).cpu().numpy())
                    else:
                        for ids in genes.split(2048):
                            query = self.model.encode(ids, path[None, :].expand(len(ids), -1))
                            scores = self.model.score(query, anchors[None, :].expand(len(ids), -1))
                            chunks.append(((scores.max(1).values + scores.mean(1)) / 2).cpu().numpy())
                    results.append(np.concatenate(chunks))
                arrays['bma_' + direction] = np.stack(results)
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise FloatingPointError('Nonfinite saved fit matrix')
        directory = self.output / 'fits'
        directory.mkdir(exist_ok=True)
        path = directory / f'step-{self.step:06d}.npz'
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.curve.append({'step': self.step, 'fit_seconds': time.monotonic() - before,
                           'elapsed_seconds': time.monotonic() - self.started,
                           'empty_control': int(arrays['empty_control'].sum()), 'empty_complex': int(arrays['empty_complex'].sum()),
                           'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
        write_json(self.output / 'curve.json', self.curve)
        self.checkpoint()

    def run(self):
        self.fit()
        while self.step < 6000:
            if self.stop_requested or time.monotonic() - self.started >= self.config['maximum_seconds']:
                self.flush()
                write_json(self.output / 'INCOMPLETE.json', {'step': self.step, 'reason': 'time_or_signal_cap'})
                return 75
            self.update()
            if self.step % 1000 == 0:
                self.fit()
        self.flush()
        for name in ('identity.json', 'curve.json', 'training.jsonl'):
            self.artifacts[name] = sha(self.output / name)
        write_json(self.output / 'COMPLETE.json', {'identity_sha256': self.identity_sha, 'step': self.step,
                   'artifacts': self.artifacts, 'elapsed_seconds': time.monotonic() - self.started,
                   'selection': 'none; fixed6000', 'source_pair_count': len(self.bank['pairs'])})
        return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    try:
        Path(args.output).mkdir()
    except FileExistsError:
        parser.error('Output already exists; preserving all prior artifacts')
    try:
        sys.exit(Pilot(args.config, args.output).run())
    except SystemExit:
        raise
    except BaseException as error:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'ATTENTION.json', {'error': repr(error)})
        raise
