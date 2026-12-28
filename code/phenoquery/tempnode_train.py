"""Bounded supervised UltraQuery pilot with an anonymous phenotype-star head."""
import argparse
import copy
import fcntl
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, read_json, sha, write_json
from .common import cal, eligible, key, metrics, ranks
from .tempnode_graph import StarGraph


def model_configuration(path):
    import yaml
    text = re.sub(r'\{\{.*?\}\}', 'null', Path(path).read_text())
    config = yaml.safe_load(text)['model']['model']
    if config.pop('class') != 'Ultra':
        raise ValueError('Released configuration must construct Ultra')
    for name, expected in (('relation_model', 'RelNBFNet'), ('entity_model', 'QueryNBFNet')):
        settings = config[name]
        required = {'class': expected, 'input_dim': 64, 'hidden_dims': [64] * 6,
                    'message_func': 'distmult', 'aggregate_func': 'sum',
                    'short_cut': True, 'layer_norm': True}
        if any(settings.get(k) != v for k, v in required.items()):
            raise ValueError(f'Released model semantics differ: {name}')
        settings.update(activation='relu', concat_hidden=False, num_mlp_layer=2)
    return config


def capture_rng(rng):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all(), 'sampler': rng.bit_generator.state}


def restore_rng(value, rng):
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'])
    torch.cuda.set_rng_state_all(value['cuda'])
    rng.bit_generator.state = value['sampler']


class Pilot:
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
        if config['updates'] != 500 or config['seed'] != 0 or config['fit_every'] != 100:
            raise ValueError('Pilot must retain reviewed 500/seed0/100 protocol')
        if not torch.cuda.is_available():
            raise RuntimeError('An allocated CUDA GPU is required')
        self.device = torch.device('cuda:0')
        self.graph = StarGraph(config['graph_dir'], self.device)
        self.meta = self.graph.meta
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
                         'task': 'single-supervised-reserved-isolated-target',
                         'patient_parameters': 0, 'optimizer': 'fresh-AdamW-lr1e-5-wd0',
                         'torch': torch.__version__}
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

    def request_stop(self, signum, frame):
        self.stop_requested = True

    def score(self, anchors):
        graph = self.graph.build(anchors)
        relation = torch.as_tensor([self.meta['target_relation']], device=self.device)
        rels = self.model.relation_model(graph.relation_graph, query=relation)
        query = rels[:, self.meta['target_relation']]
        head = torch.zeros((1, graph.num_nodes, 64), device=self.device)
        head[:, self.graph.patient] = query
        logits = self.model.entity_model(graph, head, rels, query)
        result = logits[0, self.candidates]
        if not torch.isfinite(result).all():
            raise FloatingPointError('Nonfinite candidate logits')
        return result

    def fit(self):
        path = self.output / 'fits' / f'step-{self.step:06d}.npz'
        with torch.no_grad():
            rows = []
            for disease in self.meta['panel_diseases']:
                rows.append(self.score(self.meta['profiles'][disease]).cpu().numpy())
                print(json.dumps({'event': 'fit-query', 'step': self.step, 'disease': disease,
                                  'completed': len(rows)}), flush=True)
            real = np.stack(rows)
            arrays = {'real': real, 'empty': self.score([]).cpu().numpy()}
            if self.step == self.config['updates']:
                arrays['permuted'] = np.stack([self.score(self.meta['permuted_panel'][d]).cpu().numpy()
                                              for d in self.meta['panel_diseases']])
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        row = {'step': self.step, 'scheduled': self.step % 100 == 0,
               'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'elapsed_seconds': time.monotonic() - self.started,
               'raw': metrics(ranks(real, self.meta['panel_diseases'], self.meta['candidate_names'], self.meta['panel_rows'])),
               'calibrated': metrics(ranks(cal(real), self.meta['panel_diseases'], self.meta['candidate_names'], self.meta['panel_rows']))}
        self.curve.append(row)
        write_json(self.output / 'curve.json', self.curve)
        print(json.dumps({'event': 'fit', **row}), flush=True)

    def commit(self):
        if self.committed_step == self.step:
            return
        path = self.output / 'checkpoints' / f'step-{self.step:06d}.pt'
        atomic_torch_save(path, {'step': self.step, 'identity_sha256': self.identity_sha,
                                'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                                'rng': capture_rng(self.rng)})
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        log_bytes = self.log.read_bytes() if self.log.exists() else b''
        import hashlib
        progress = {'step': self.step, 'identity_sha256': self.identity_sha,
                    'checkpoint': str(path.relative_to(self.output)), 'checkpoint_sha256': sha(path),
                    'artifacts': self.artifacts, 'curve': self.curve,
                    'log_bytes': len(log_bytes), 'log_prefix_sha256': hashlib.sha256(log_bytes).hexdigest()}
        write_json(self.output / 'progress.json', progress)
        self.committed_step = self.step

    def restore(self):
        progress = read_json(self.output / 'progress.json')
        if progress['identity_sha256'] != self.identity_sha:
            raise ValueError('Resume identity changed')
        for name, digest in progress['artifacts'].items():
            if sha(self.output / name) != digest:
                raise ValueError(f'Committed artifact changed: {name}')
        checkpoint = torch.load(self.output / progress['checkpoint'], map_location='cpu', weights_only=False)
        if checkpoint['identity_sha256'] != self.identity_sha or checkpoint['step'] != progress['step']:
            raise ValueError('Checkpoint identity/step mismatch')
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.step = checkpoint['step']
        self.committed_step = self.step
        self.artifacts = progress['artifacts']
        self.curve = progress['curve']
        data = self.log.read_bytes() if self.log.exists() else b''
        import hashlib
        prefix = data[:progress['log_bytes']]
        if len(prefix) != progress['log_bytes'] or hashlib.sha256(prefix).hexdigest() != progress['log_prefix_sha256']:
            raise ValueError('Committed training log prefix changed')
        recovery = self.output / 'recovery' / str(time.time_ns())
        extra = [path for folder in ('fits', 'checkpoints') for path in (self.output / folder).glob('*')
                 if str(path.relative_to(self.output)) not in self.artifacts]
        if len(data) > len(prefix) or extra or (self.output / 'PAUSED.json').exists():
            recovery.mkdir(parents=True)
            if len(data) > len(prefix):
                (recovery / 'uncommitted-log-suffix').write_bytes(data[len(prefix):])
                self.log.write_bytes(prefix)
            for index, path in enumerate(extra):
                path.rename(recovery / f'{index}-{path.name}')
            if (self.output / 'PAUSED.json').exists():
                (self.output / 'PAUSED.json').rename(recovery / 'PAUSED.json')
        write_json(self.output / 'curve.json', self.curve)
        restore_rng(checkpoint['rng'], self.rng)

    def update(self):
        disease = self.training_diseases[int(self.rng.integers(len(self.training_diseases)))]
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
                  'phenotypes': len(set(self.meta['profiles'][disease]))}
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
        initial = self.curve[0]['calibrated']
        choices = [row for row in self.curve if row['scheduled'] and eligible(row['calibrated'], initial)]
        selected = max(choices, key=lambda row: (*key(row['calibrated']), -row['step']))
        write_json(self.output / 'selection.json', {'primary_step': 500, 'secondary_step': selected['step'],
                                                  'rule': 'H1/H10>=step0;lexH10,H1,MRR,-MR;earliest'})
        for name in ('identity.json', 'training.jsonl', 'curve.json', 'selection.json', 'progress.json'):
            self.artifacts[name] = sha(self.output / name)
        write_json(complete_path, {'status': 'complete', 'step': self.step,
                                   'identity_sha256': self.identity_sha, 'artifacts': self.artifacts})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        return Pilot(args.config, args.output).run()
    except BaseException as error:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'ATTENTION.json', {'error': repr(error), 'time_ns': time.time_ns()})
        raise


if __name__ == '__main__':
    sys.exit(main())
