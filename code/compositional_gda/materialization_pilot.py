"""Finite matched TRAIN materialization pilot with full saved endpoint and BMA scores."""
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
from compositional_gda.axiom_pilot import Pilot, Sampler
from compositional_gda.materialization_core import load_bank, initialize, update, auxiliary_scores, bma_scores


class MaterializationPilot(Pilot):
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
        if (config['mode'] not in ('direct', 'path') or config['model'] not in ('betae', 'geometre')
                or config['updates'] != 2000
                or config['fit_every'] != 1000 or not 0 < config['maximum_seconds'] <= 550):
            raise ValueError('Unreviewed model/condition/budget')
        for name, digest in config['source_hashes'].items():
            if sha(Path(__file__).with_name(name)) != digest:
                raise ValueError('Frozen source differs: ' + name)
        self.bank, self.pools = load_bank(config['bank'])
        if sha(Path(config['bank']) / 'COMPLETE.json') != config['bank_complete_sha256']:
            raise ValueError('Frozen bank identity differs')
        if not torch.cuda.is_available():
            raise RuntimeError('Authorized GPU0 required')
        self.device = torch.device('cuda:0')
        self.model, self.optimizer = initialize(self.bank, config['model'])
        self.sampler = Sampler(self.bank, self.pools)
        self.identity = {'format': 'TRAIN-materialization-pilot-v1', 'config': config,
                         'bank_complete_sha256': config['bank_complete_sha256'],
                         'model': config['model'], 'mode': config['mode'],
                         'condition_graph': 'graph-materialized.npz' if config['mode'] == 'direct' else 'graph-unmaterialized.npz',
                         'condition_graph_sha256': sha(Path(config['bank']) / ('graph-materialized.npz' if config['mode'] == 'direct' else 'graph-unmaterialized.npz')),
                         'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'numpy': np.__version__,
                         'python': sys.version, 'optimizer': 'Adam', 'learning_rate': 1e-4,
                         'negative_count': 32, 'base_slots': 96, 'auxiliary_slots': 32,
                         'beta_hidden': 1600 if config['model'] == 'betae' else None,
                         'beta_layers': 2 if config['model'] == 'betae' else None,
                         'loss': '.75 weighted common1p + .25 weighted paired fulljoin endpoint logistic',
                         'parameters': sum(p.numel() for p in self.model.parameters()),
                         'dim': 100, 'gamma': 60 if config['model'] == 'betae' else 20,
                         'alpha': None if config['model'] == 'betae' else .2,
                         'membership': 'not applicable' if config['model'] == 'betae' else 'disabled',
                         'diagnosis': 'full direct/path BMA readout matrix in both training conditions; fixed maxmean aggregation',
                         'selection': 'none; fixed final', 'resume': 'no CLI; fresh isolated recovery only'}
        self.identity_sha = canonical_sha(self.identity)
        self.artifacts, self.curve, self.pending = {}, [], []
        self.step = 0
        write_json(self.output / 'identity.json', self.identity)
        self.log = self.output / 'training.jsonl'

    def update(self):
        receipt, audit = update(self.model, self.optimizer, self.sampler, self.bank, self.config['mode'])
        self.step += 1
        receipt['step'] = self.step
        self.pending.append((self.step, *audit))
        with self.log.open('a') as handle:
            handle.write(json.dumps(receipt) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        if self.step % 250 == 0:
            self.flush()
        if self.step % 100 == 0:
            print(json.dumps({'step': self.step, 'loss': receipt['loss'], 'elapsed_seconds': time.monotonic() - self.started}), flush=True)

    @torch.no_grad()
    def fit(self):
        before = time.monotonic()
        arrays = {}
        for mode in ('direct', 'path'):
            for direction in ('forward', 'inverse'):
                arrays['aux_' + mode + '_' + direction] = auxiliary_scores(self.model, self.bank, mode, direction)
        train = self.bank['clinical']['train']['profiles']
        validation = self.bank['clinical']['validation']['profiles']
        for readout in ('direct', 'path'):
            for direction in ('forward', 'inverse'):
                values = bma_scores(self.model, self.bank, train + validation, direction, readout=readout)
                arrays['clinical_' + readout + '_train_' + direction] = values[:len(train)]
                arrays['clinical_' + readout + '_validation_' + direction] = values[len(train):]
        if any(not np.isfinite(values).all() for values in arrays.values()):
            raise FloatingPointError('Nonfinite saved fit scores')
        directory = self.output / 'fits'
        directory.mkdir(exist_ok=True)
        path = directory / f'step-{self.step:06d}.npz'
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.curve.append({'step': self.step, 'fit_seconds': time.monotonic() - before,
                           'elapsed_seconds': time.monotonic() - self.started,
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
                   'selection': 'none; fixed final', 'query_count': 32})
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
        raise SystemExit(MaterializationPilot(args.config, args.output).run())
    except SystemExit:
        raise
    except BaseException as error:
        write_json(Path(args.output) / 'ATTENTION.json', {'error': repr(error)})
        raise
