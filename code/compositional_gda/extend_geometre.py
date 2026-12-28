"""Explicit, provenance-preserving budget extension of a completed GeometrE mining run."""
import argparse
import json
from pathlib import Path
import signal
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda import debug_train
from compositional_gda.common import atomic_copy, atomic_torch_save, canonical_sha, read_json, sha, write_json
from compositional_gda.debug_train import STRUCTURES
from compositional_gda.geometre_hardneg import MiningRun
from compositional_gda.fit_diagnostics import environment, score_matrix
from compositional_gda.train import acquire_lock


class ExtendedMiningRun(MiningRun):
    """Continue all parent state in a new directory with a larger final budget."""

    def __init__(self, args):
        super().__init__(args)
        self.parent = args.extend_from.resolve()
        parent_identity = read_json(self.parent / 'identity.json')
        self.parent_complete = read_json(self.parent / 'COMPLETE.json')
        self.parent_sha = canonical_sha(parent_identity)
        if self.parent_complete['identity_sha256'] != self.parent_sha:
            raise ValueError('Parent completion identity differs')
        current = json.loads(json.dumps(self.identity))
        previous = json.loads(json.dumps(parent_identity))
        changes = {}
        for key in ('steps', 'name'):
            changes[key] = {'parent': previous['model'][key], 'extension': current['model'][key]}
            current['model'][key] = previous['model'][key]
        if current != previous:
            raise ValueError('Only steps and name may differ from parent identity')
        if self.config['steps'] <= parent_identity['model']['steps'] or self.config['name'] == parent_identity['model']['name']:
            raise ValueError('Extension requires a larger budget and distinct name')
        if self.run_dir.resolve() == self.parent:
            raise ValueError('Parent directory is immutable')
        self.extension = {'parent_run': str(self.parent), 'parent_identity_sha256': self.parent_sha,
                          'parent_resume_sha256': sha(self.parent / 'resume.pt'),
                          'parent_complete_sha256': sha(self.parent / 'COMPLETE.json'),
                          'parent_step': self.parent_complete['steps'], 'allowed_model_changes': changes,
                          'extension_source_sha256': sha(__file__)}
        self.identity['extension'] = self.extension
        self.identity_sha256 = canonical_sha(self.identity)

    def bootstrap(self):
        for name, digest in self.parent_complete['files'].items():
            if sha(self.parent / name) != digest:
                raise ValueError(f'Parent artifact changed: {name}')
        state = torch.load(self.parent / 'resume.pt', map_location='cpu', weights_only=False)
        if state['identity_sha256'] != self.parent_sha or state['step'] != self.extension['parent_step']:
            raise ValueError('Parent resume identity or final step differs')
        if state['step'] != self.parent_complete['final']['step']:
            raise ValueError('Parent final fit differs')
        if state['step'] != read_json(self.parent / 'identity.json')['model']['steps']:
            raise ValueError('Parent did not finish its configured budget')
        for key in ('rng', 'positive_rng', 'negative_rng', 'target_rng', 'optimizer', 'exposures'):
            if key not in state:
                raise ValueError(f'Parent continuation state missing: {key}')
        if state['curve'] != read_json(self.parent / 'curve.json'):
            raise ValueError('Parent curve differs from continuation state')
        for name in STRUCTURES:
            counts = state['exposures'][name]
            if counts.shape != self.exposures[name].shape or counts.sum() != state['step'] * self.config['batch_size'] // 2:
                raise ValueError('Parent exposure shape or draw total differs')
        self.model.load_state_dict(state['model'])
        self.model.eval()
        score_path = f"fit/step-{state['step']:06d}-scores.npz"
        with np.load(self.parent / score_path) as saved:
            for name in STRUCTURES:
                a = self.arrays
                actual = score_matrix(self.model, a[f'{name}_anchors'], a[f'{name}_path'], a[f'{name}_candidates'], self.device,
                                      self.config['query_chunk'], self.config['score_chunk_elements'], self.config['dim'])
                if not np.array_equal(actual, saved[f'{name}_scores']):
                    raise ValueError(f'Parent boundary score replay differs: {name}')
                with np.load(self.parent / 'exposure-counts.npz') as exposures:
                    if not np.array_equal(state['exposures'][name], exposures[name]):
                        raise ValueError('Parent exposure counts differ')
        if any(path.name != '.lock' for path in self.run_dir.iterdir()):
            raise ValueError('Extension output must be empty')
        for name, digest in state['artifacts'].items():
            if self.parent_complete['files'].get(name) != digest:
                raise ValueError(f'Parent resume artifact manifest differs: {name}')
            atomic_copy(self.parent / name, self.path(name), digest)
        for name in ('sample.npz', 'training.jsonl', 'curve.json', 'exposure-counts.npz'):
            atomic_copy(self.parent / name, self.path(name), self.parent_complete['files'][name])
        write_json(self.path('identity.json'), self.identity)
        write_json(self.path('provenance.json'), {'identity_sha256': self.identity_sha256, 'environment': environment(self.device),
                                                'extension': self.extension, 'parent_boundary_scores_exact': True,
                                                'inherited_checkpoint_identity_sha256': self.parent_sha})
        self.restore_rng(state['rng'])
        state['identity_sha256'] = self.identity_sha256
        atomic_torch_save(self.path('resume.pt'), state)

    def execute(self):
        if not self.path('identity.json').exists():
            self.bootstrap()
        return super().execute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--extend-from', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--deadline-seconds', type=float, default=10200)
    args = parser.parse_args()
    lock = acquire_lock(args.run_dir)
    if lock is None:
        return 3
    previous = {number: signal.signal(number, debug_train.request_pause) for number in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        return ExtendedMiningRun(args).execute()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        lock.close()


if __name__ == '__main__':
    sys.exit(main())
