"""TRAIN-disease bridge intervention with pair-excluded anonymous patients."""
import argparse
import copy
import fcntl
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from .common import cal, metrics
from .tempnode_traindisease_graph import PairGraphs
from .tempnode_train import Pilot, model_configuration


def measure(scores, meta, filtered):
    positions = {gene: index for index, gene in enumerate(meta['candidate_names'])}
    all_ranks, patients = [], []
    for index, disease in enumerate(meta['panel_diseases']):
        row = scores[index]
        positive = np.asarray([positions[g] for g in meta['training_answers'][disease]], dtype=np.int64)
        negative = np.ones(len(row), dtype=bool)
        negative[positive] = False
        competitor = row[negative] if filtered else row
        ranks = []
        for position in positive:
            equal = np.count_nonzero(competitor == row[position]) - (0 if filtered else 1)
            ranks.append(float(1 + np.count_nonzero(competitor > row[position]) + .5 * equal))
        all_ranks.extend(ranks)
        best_negative = float(row[negative].max())
        patients.append({'disease': disease, 'positive_genes': meta['training_answers'][disease],
                         'ranks': ranks, **metrics(np.asarray(ranks)),
                         'minimum_positive_score': float(row[positive].min()),
                         'mean_positive_score': float(row[positive].mean()),
                         'best_nonanswer_score': best_negative,
                         'minimum_positive_margin': float(row[positive].min()) - best_negative,
                         'mean_positive_margin': float(row[positive].mean()) - best_negative})
    return {'answer_micro': metrics(np.asarray(all_ranks)),
            'query_macro': {name: float(np.mean([patient[name] for patient in patients]))
                            for name in ('hits@1', 'hits@10', 'mrr', 'mr')}, 'per_patient': patients}


class TrainDiseasePilot(Pilot):
    def __init__(self, config_path, output):
        self.config_path = Path(config_path).resolve()
        self.config = read_json(self.config_path)
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = open(self.output / 'writer.lock', 'a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.stop_requested = False
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.request_stop)
        self.started = time.monotonic()
        config = self.config
        if config['updates'] != 2000 or config['seed'] != 0 or config['fit_every'] != 100:
            raise ValueError('Pilot must retain reviewed 2000/seed0/100 overfit protocol')
        if not torch.cuda.is_available():
            raise RuntimeError('An allocated CUDA GPU is required')
        self.device = torch.device('cuda:0')
        self.graph = PairGraphs(config['graph_dir'], self.device)
        self.panel = read_json(config['panel'])
        if sha(config['panel']) != config['panel_sha256'] or self.panel['graph_complete_sha256'] != self.graph.collection['base_complete_sha256'] or self.graph.collection['panel_sha256'] != sha(config['panel']):
            raise ValueError('Fixed TRAIN panel identity changed')
        full_meta = self.graph.meta
        diseases = self.panel['diseases']
        if len(diseases) != 16 or len(set(diseases)) != 16 or len(self.panel['training_order']) != 2000:
            raise ValueError('Fixed panel/order dimensions differ')
        if self.panel['swap_indices'] != [index ^ 1 for index in range(16)]:
            raise ValueError('Paired profile swap differs')
        seen_genes, seen_profiles = set(), set()
        for index, disease in enumerate(diseases):
            if (full_meta['training_answers'].get(disease) != self.panel['answers'][disease]
                    or full_meta['profiles'][disease] != self.panel['profiles'][disease]):
                raise ValueError('Panel is not complete TRAIN supervision/profiles')
            profile = tuple(sorted(self.panel['profiles'][disease]))
            genes = set(self.panel['answers'][disease])
            donor = diseases[index ^ 1]
            if (not profile or profile in seen_profiles or not genes or genes & seen_genes
                    or len(profile) != len(self.panel['profiles'][donor])):
                raise ValueError('Panel distinctness, disjointness or paired arity differs')
            seen_genes.update(genes)
            seen_profiles.add(profile)
        if np.bincount(self.panel['training_order'], minlength=16).tolist() != [125] * 16:
            raise ValueError('Balanced training exposure differs')
        self.meta = dict(full_meta)
        self.meta.update(profiles=self.panel['profiles'], training_answers=self.panel['answers'],
                         panel_diseases=diseases,
                         panel_rows=[(gene, disease) for disease in diseases for gene in self.panel['answers'][disease]])
        self.meta.pop('permuted_panel', None)
        self.rng = np.random.default_rng(0)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        sys.path.insert(0, config['ultra_root'])
        from ultra.models import Ultra
        settings = model_configuration(config['released_config'])
        self.model = Ultra(rel_model_cfg=copy.deepcopy(settings['relation_model']),
                           entity_model_cfg=copy.deepcopy(settings['entity_model'])).to(self.device)
        for field in ('pretrained', 'released_config'):
            if sha(config[field]) != config[field + '_sha256']:
                raise ValueError(f'Pinned input changed: {field}')
        state = torch.load(config['pretrained'], map_location='cpu', weights_only=False)['model']
        prefix = 'model.model.'
        if not all(name.startswith(prefix) for name in state):
            raise ValueError('Unexpected UltraQuery released checkpoint prefix')
        self.model.load_state_dict({name[len(prefix):]: value for name, value in state.items()}, strict=True)
        self.model.eval()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-5, weight_decay=0)
        self.candidates = torch.as_tensor(self.meta['candidate_ids'], device=self.device)
        self.positions = {gene: index for index, gene in enumerate(self.meta['candidate_names'])}
        self.training_diseases = sorted(self.meta['training_answers'])
        self.positive = {d: np.asarray([self.positions[g] for g in genes], dtype=np.int64)
                         for d, genes in self.meta['training_answers'].items()}
        if any(not len(value) for value in self.positive.values()):
            raise ValueError('A training episode lacks positives')
        self.identity = {'format': 1, 'config': config, 'config_sha256': sha(self.config_path),
                         'graph_complete_sha256': self.graph.identity, 'model_configuration': settings,
                         'pretrained_sha256': sha(config['pretrained']),
                         'released_config_sha256': sha(config['released_config']),
                         'source_hashes': {str(Path(path).resolve()): sha(path) for path in config['source_files']},
                         'parameters': sum(p.numel() for p in self.model.parameters()),
                         'task': 'single-supervised-active-GDA-target-TRAIN-bridges-pair-excluded',
                         'patient_parameters': 0, 'optimizer': 'fresh-AdamW-lr1e-5-wd0',
                         'torch': torch.__version__, 'diagnostic': 'fixed16-TRAIN-overfit-TRAIN-disease-bridges-pair-excluded',
                         'pair_graphs': self.graph.collection,
                         'panel_sha256': sha(config['panel'])}
        for field in ('pretrained', 'released_config'):
            if sha(config[field]) != config[field + '_sha256']:
                raise ValueError(f'Pinned input changed: {field}')
        for path, digest in config['source_hashes'].items():
            if sha(path) != digest:
                raise ValueError(f'Pinned source changed: {path}')
        self.identity_sha = canonical_sha(self.identity)
        self.step = 0
        self.committed_step = -1
        self.artifacts = {}
        self.curve = []
        self.log = self.output / 'training.jsonl'


    def fit(self):
        path = self.output / 'fits' / f'step-{self.step:06d}.npz'
        real, empty = [], []
        with torch.no_grad():
            for pair in range(8):
                self.graph.activate(pair)
                prior = self.score([]).cpu().numpy()
                for index in (2 * pair, 2 * pair + 1):
                    disease = self.meta['panel_diseases'][index]
                    real.append(self.score(self.meta['profiles'][disease]).cpu().numpy())
                    empty.append(prior.copy())
        real, empty = np.stack(real), np.stack(empty)
        arrays = {'real': real, 'swapped': real[self.panel['swap_indices']], 'empty': empty}
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        row = {'step': self.step, 'scheduled': self.step % 100 == 0,
               'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'elapsed_seconds': time.monotonic() - self.started,
               'row_pair_complete_sha256': [self.graph.collection['pairs'][i // 2]['complete_sha256'] for i in range(16)]}
        for view, matrix in (('real', arrays['real']), ('swapped', arrays['swapped']),
                             ('empty', empty)):
            row[view] = {'raw_filtered': measure(matrix, self.meta, True),
                         'raw_unfiltered': measure(matrix, self.meta, False)}
            if view != 'empty':
                row[view].update(calibrated_filtered=measure(cal(matrix), self.meta, True),
                                 calibrated_unfiltered=measure(cal(matrix), self.meta, False))
        self.curve.append(row)
        write_json(self.output / 'curve.json', self.curve)
        print(json.dumps({'event': 'fit', 'step': self.step,
                          'raw_filtered_micro': row['real']['raw_filtered']['answer_micro'],
                          'raw_filtered_macro': row['real']['raw_filtered']['query_macro'],
                          'elapsed_seconds': row['elapsed_seconds']}), flush=True)

    def update(self):
        disease = self.panel['diseases'][self.panel['training_order'][self.step]]
        self.graph.activate(self.panel['diseases'].index(disease) // 2)
        positive = self.positive[disease]
        eligible_ids = np.setdiff1d(np.arange(len(self.candidates)), positive, assume_unique=True)
        uniform = self.rng.choice(eligible_ids, 32, replace=False)
        remaining = np.setdiff1d(eligible_ids, uniform, assume_unique=True)
        proposals = self.rng.choice(remaining, 256, replace=False)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.score(self.meta['profiles'][disease])
        scores = logits.detach().cpu().numpy()[proposals]
        selected = np.lexsort((proposals, -scores))[:32]
        choice = np.concatenate((positive, uniform, proposals[selected]))
        selected_logits = logits[torch.as_tensor(choice, device=self.device)]
        loss = torch.logsumexp(selected_logits, 0) - logits[torch.as_tensor(positive, device=self.device)].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise FloatingPointError('Nonfinite raw gradient')
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.step += 1
        record = {'step': self.step, 'disease': disease, 'positive': positive.tolist(),
                  'uniform': uniform.tolist(), 'proposals': proposals.tolist(),
                  'proposal_scores': scores.tolist(), 'selected_positions': selected.tolist(),
                  'loss': float(loss.detach()), 'gradient_norm': float(norm),
                  'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'phenotypes': len(set(self.meta['profiles'][disease])),
                  'pair_index': self.graph.active, 'pair_complete_sha256': self.graph.graph.identity}
        with open(self.log, 'a') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps({'event': 'update', 'step': self.step, 'loss': record['loss'],
                          'disease': disease, 'elapsed_seconds': time.monotonic() - self.started}), flush=True)


    def run(self):
        complete_path = self.output / 'COMPLETE.json'
        if complete_path.exists():
            complete = read_json(complete_path)
            if complete['identity_sha256'] != self.identity_sha:
                raise ValueError('Completed root identity differs')
            for name, digest in complete['artifacts'].items():
                if sha(self.output / name) != digest:
                    raise ValueError(f'Completed artifact changed: {name}')
            return
        identity_path = self.output / 'identity.json'
        if (self.output / 'progress.json').exists():
            if canonical_sha(read_json(identity_path)) != self.identity_sha:
                raise ValueError('Saved identity differs')
            self.restore()
        else:
            if identity_path.exists():
                raise RuntimeError('Interrupted precommit root requires preserved manual recovery')
            write_json(identity_path, self.identity)
            self.fit()
            self.commit()
        while self.step < self.config['updates']:
            if self.stop_requested or time.monotonic() - self.started >= self.config['max_seconds']:
                self.commit()
                write_json(self.output / 'PAUSED.json', {'step': self.step, 'identity_sha256': self.identity_sha})
                return 75
            self.update()
            if self.step % self.config['fit_every'] == 0:
                self.fit()
                self.commit()
        write_json(self.output / 'outcome.json', {'primary_step': 2000, 'selection': 'none',
                                                'cohort': 'fixed16TRAIN', 'calibration': 'secondary only'})
        for name in ('identity.json', 'training.jsonl', 'curve.json', 'outcome.json', 'progress.json'):
            self.artifacts[name] = sha(self.output / name)
        write_json(complete_path, {'status': 'complete', 'step': self.step,
                                   'identity_sha256': self.identity_sha, 'artifacts': self.artifacts})



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        return TrainDiseasePilot(args.config, args.output).run()
    except BaseException as error:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'ATTENTION.json', {'error': repr(error), 'time_ns': time.time_ns()})
        raise


if __name__ == '__main__':
    sys.exit(main())
