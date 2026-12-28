"""Matched clinical full-profile pooling pilot with empirical exact-input labels."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.axiom_pilot import Pilot
from compositional_gda.profile_pool_core import ProfileSampler, load_bank, initialize, update, pooled_scores, native_bma_scores, sensitivity


class ProfilePoolPilot(Pilot):
    def __init__(self, config_path, output):
        self.config = read_json(config_path)
        self.output = Path(output)
        self.lock = open(self.output / 'writer.lock', 'a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.started = time.monotonic()
        self.stop_requested = False
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, self.stop)
        config = self.config
        if (config['mode'] not in ('pool', 'singleton') or config['updates'] != 6000 or config['fit_every'] != 1000
                or not 0 < config['maximum_seconds'] <= 550):
            raise ValueError('Unreviewed condition or budget')
        for name, digest in config['source_hashes'].items():
            if sha(Path(__file__).with_name(name)) != digest:
                raise ValueError('Frozen source differs: ' + name)
        self.bank, self.pools = load_bank(config['bank'])
        if sha(Path(config['bank']) / 'COMPLETE.json') != config['bank_complete_sha256']:
            raise ValueError('Frozen empirical clinical bank differs')
        if not torch.cuda.is_available():
            raise RuntimeError('Authorized physicalGPU0 required')
        self.device = torch.device('cuda:0')
        self.model, self.optimizer = initialize(self.bank)
        self.sampler = ProfileSampler(self.bank, self.pools)
        self.identity = {'format': 'empirical-profile-pool-pilot-v1', 'config': config, 'mode': config['mode'],
                         'bank_complete_sha256': config['bank_complete_sha256'],
                         'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'numpy': np.__version__,
                         'python': sys.version, 'parameters': sum(p.numel() for p in self.model.parameters()),
                         'pool_parameters': sum(p.numel() for p in self.model.profile_pool.parameters()),
                         'dim': 100, 'gamma': 20, 'alpha': .2, 'membership': 'disabled',
                         'optimizer': 'Adam', 'learning_rate': 1e-4, 'gradient_clipping': None,
                         'loss': '.75 weighted common1p + .25 weighted empirical clinical gene logistic',
                         'base_slots': 96, 'auxiliary_slots': 32, 'negative_count': 32,
                         'source_mixture': 'each of16 profiles twice per update; mergedprofile cardinality weights',
                         'truth': 'same canonical TRAIN-profile observed GDA union; not logical phenotype conjunction',
                         'known_query_gene_pairs': sum(len(row['positive_ids']) for row in self.bank['profiles']),
                         'patient_gene_pairs': sum(len(row['patient_positive_ids']) for row in self.bank['profiles']),
                         'readouts': 'pooled inverse two-hop and native inverse BMA in both conditions',
                         'empty_profiles': 'rejected by encoder; explicit external abstention, never calibrated',
                         'pool_active_in_training': config['mode'] == 'pool',
                         'gradient_scope': 'raw total/projection norms joint base+aux; pool norm auxiliary only; not Adam updates',
                         'valid_aux_HP_occurrences_per_update': 2 * sum(len(row['profile']) for row in self.bank['profiles']) if config['mode'] == 'pool' else 32,
                         'selection': 'none; fixed final', 'resume': 'no CLI; fresh isolated recovery only'}
        self.identity_sha = canonical_sha(self.identity)
        self.artifacts, self.curve, self.pending = {}, [], []
        self.step = 0
        write_json(self.output / 'identity.json', self.identity)
        self.log = self.output / 'training.jsonl'

    def update(self):
        record, audit = update(self.model, self.optimizer, self.sampler, self.bank, self.config['mode'])
        self.step += 1
        record['step'] = self.step
        self.pending.append((self.step, *audit))
        with self.log.open('a') as handle:
            handle.write(json.dumps(record) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        if self.step % 250 == 0:
            self.flush()
        if self.step % 100 == 0:
            print(json.dumps({'step': self.step, 'loss': record['loss'], 'elapsed_seconds': time.monotonic() - self.started}), flush=True)

    def flush(self):
        if not self.pending:
            return
        first, last = self.pending[0][0], self.pending[-1][0]
        directory = self.output / 'audits'
        directory.mkdir(exist_ok=True)
        path = directory / f'step-{first:06d}-{last:06d}.npz'
        names = ('steps', 'base_queries', 'profile_queries', 'singleton_hp', 'positive', 'negative')
        arrays = {name: np.stack([row[i] for row in self.pending]) for i, name in enumerate(names)}
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.pending = []

    @torch.no_grad()
    def fit(self):
        before = time.monotonic()
        train = [row['profile'] for row in self.bank['profiles']]
        validation = self.bank['validation']['profiles']
        profiles = train + validation
        pooled, geometry = pooled_scores(self.model, self.bank, profiles, return_geometry=True)
        native = native_bma_scores(self.model, self.bank, profiles)
        arrays = {'train_pooled': pooled[:len(train)], 'validation_pooled': pooled[len(train):],
                  'train_bma': native[:len(train)], 'validation_bma': native[len(train):],
                  'query_center': geometry['center'], 'query_width': geometry['width'],
                  'pooled_center': geometry['pooled_center'], 'pooled_width': geometry['pooled_width']}
        if any(not np.isfinite(values).all() for values in arrays.values()):
            raise FloatingPointError('Nonfinite saved clinical fit')
        directory = self.output / 'fits'
        directory.mkdir(exist_ok=True)
        path = directory / f'step-{self.step:06d}.npz'
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.curve.append({'step': self.step, 'fit_seconds': time.monotonic() - before,
                           'elapsed_seconds': time.monotonic() - self.started,
                           'sensitivity': sensitivity(self.model, self.bank, train) if self.step in (0, self.config['updates']) else None,
                           'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
        write_json(self.output / 'curve.json', self.curve)
        self.checkpoint()

    def run(self):
        self.fit()
        while self.step < self.config['updates']:
            if self.stop_requested or time.monotonic() - self.started >= self.config['maximum_seconds']:
                self.flush()
                write_json(self.output / 'INCOMPLETE.json', {'step': self.step, 'reason': 'time_or_signal_cap'})
                return 75
            self.update()
            if self.step % self.config['fit_every'] == 0:
                self.fit()
        self.flush()
        for name in ('identity.json', 'curve.json', 'training.jsonl'):
            self.artifacts[name] = sha(self.output / name)
        write_json(self.output / 'COMPLETE.json', {'identity_sha256': self.identity_sha, 'step': self.step,
                   'artifacts': self.artifacts, 'elapsed_seconds': time.monotonic() - self.started,
                   'selection': 'none; fixed final', 'query_count': 16})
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
        parser.error('Existing output preserved; no resume CLI')
    try:
        raise SystemExit(ProfilePoolPilot(args.config, args.output).run())
    except SystemExit:
        raise
    except BaseException as error:
        write_json(Path(args.output) / 'ATTENTION.json', {'error': repr(error)})
        raise
