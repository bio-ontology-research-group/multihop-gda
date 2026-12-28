"""Full training-bank context/model-negative study with committed segment resume."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, read_json, sha, write_json
from compositional_gda.modelhard_train import ModelHardPilot
from compositional_gda.intersection_train import sample_rows


class EligiblePools:
    """Materialize only the requested query's complete-answer complement."""

    def __init__(self, candidates, records):
        self.candidates, self.records = candidates, records

    def __getitem__(self, row):
        return self.candidates[~np.isin(self.candidates, self.records[row]['shared_answers'])]


class FullModelHard(ModelHardPilot):
    """Keep diagnostic evaluation small while sampling the full TRAIN pair inventory."""

    def __init__(self, args):
        self.segment_started = time.monotonic()
        self.deadline = args.deadline_seconds
        self.stopping = False
        requested = Path(args.run_dir).resolve()
        full_config = read_json(args.config)
        expected = {'steps': 50000, 'checkpoint_every': 1000, 'training_pairs': 15682,
                    'primary': 'fixed final50000', 'secondary': 'per-readout strict calibrated validation selection',
                    'sampling': 'uniform training pairs with replacement; resampled complete-answer positives'}
        if any(full_config.get(k) != v for k, v in expected.items()):
            raise ValueError('Full-study protocol differs')
        for key in ('data', 'bank', 'full_bank', 'pilot_config', 'negative_config'):
            if key != 'data' and sha(full_config[key]) != full_config['input_hashes'][key]:
                raise ValueError('Frozen input changed: ' + key)
        bootstrap = argparse.Namespace(data=full_config['data'], bank=full_config['bank'],
                    config=full_config['pilot_config'], negative_config=full_config['negative_config'],
                    device=args.device)
        with tempfile.TemporaryDirectory(prefix='geometre-initialize-') as temporary:
            bootstrap.output = str(Path(temporary) / 'initial')
            super().__init__(bootstrap)
        self.root = requested
        full_bank = read_json(full_config['full_bank'])
        payload = {k: v for k, v in full_bank.items() if k != 'identity_sha256'}
        if canonical_sha(payload) != full_bank['identity_sha256'] or full_bank['query_count'] != 15682:
            raise ValueError('Full bank canonical identity/count differs')
        if full_bank['prepared_identity_sha256'] != self.data.identity_sha256 or full_bank['prepared_files'] != self.data.file_digests:
            raise ValueError('Full bank data differs')
        if full_bank['query_source_sha256'] != sha(Path(__file__).with_name('intersection_queries.py')):
            raise ValueError('Full bank query construction source differs')
        if full_bank['gene_pool'] != self.bank['gene_pool'] or full_bank['disease_pool'] != self.bank['disease_pool']:
            raise ValueError('Training/evaluation typed pools differ')
        if any(len(row['anchors']) != 2 or not row['shared_answers'] for row in full_bank['queries']):
            raise ValueError('Full bank contains invalid positive pair')
        self.config = full_config
        self.identity['config'] = full_config
        self.identity['full_bank_sha256'] = sha(full_config['full_bank'])
        self.identity['full_bank_identity_sha256'] = full_bank['identity_sha256']
        self.identity['training_query_count'] = len(full_bank['queries'])
        self.identity['evaluation_bank_role'] = '128 TRAIN pairs retained solely as fixed fit diagnostic; not held-out'
        self.identity['sources']['modelhard_full_train.py'] = sha(__file__)
        self.identity['sources']['full_validation.py'] = sha(Path(__file__).with_name('full_validation.py'))
        self.identity['selection'] = {'primary': expected['primary'], 'secondary': expected['secondary'],
            'key': ['hits@10', 'hits@1', 'mrr', '-mr'],
            'eligibility': 'H1 and H10 no worse than step0; earliest exact-key tie',
            'readouts': ['bma', 'gene', 'shared'], 'scores': 'strict prezero LOO calibration then mask abstention zero'}
        self.identity['k1_diagnostic']['steps'] = [0, 50000]
        self.identity['resume'] = 'commit checkpoint after fits/audits/mining; restore optimizer and all RNG; discard uncommitted tail into recovery directory'
        self.identity_sha256 = canonical_sha(self.identity)
        self.bank = full_bank
        self.eligible = EligiblePools(self.gene_pool, full_bank['queries'])
        self.start_step = 0
        self.elapsed_previous = 0.
        self.committed_artifacts = {}
        self.finished = False
        if (self.root / 'COMPLETE.json').exists():
            completion = read_json(self.root / 'COMPLETE.json')
            if completion['identity_sha256'] != self.identity_sha256 or completion['step'] != 50000 or completion['status'] != 'complete' or read_json(self.root / 'identity.json') != self.identity:
                raise ValueError('Finished run identity differs')
            for name, digest in completion['artifacts'].items():
                relative = Path(name)
                if relative.is_absolute() or '..' in relative.parts or sha(self.root / relative) != digest:
                    raise ValueError('Finished artifact differs: ' + name)
            self.finished = True
            return
        if (self.root / 'progress.json').exists():
            self.restore()
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            if any(self.root.iterdir()):
                raise FileExistsError('Nonempty uncommitted output: ' + str(self.root))
            write_json(self.root / 'identity.json', self.identity)
            write_json(self.root / 'evaluation.json', self.metadata)
            write_json(self.root / 'bank.json', full_bank)
            self.curve = []
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.request_stop)

    def request_stop(self, signum, frame):
        self.stopping = True

    def restore(self):
        if read_json(self.root / 'identity.json') != self.identity:
            raise ValueError('Resume source/config/input/model identity mismatch')
        progress = read_json(self.root / 'progress.json')
        path = self.root / progress['checkpoint']
        if sha(path) != progress['checkpoint_sha256']:
            raise ValueError('Committed checkpoint digest mismatch')
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state['identity_sha256'] != self.identity_sha256 or state['step'] != progress['step']:
            raise ValueError('Resume checkpoint identity/step differs')
        for name, digest in state['committed_artifacts'].items():
            if sha(self.root / name) != digest:
                raise ValueError('Committed artifact mismatch: ' + name)
        self.model.load_state_dict(state['state_dict'])
        self.optimizer.load_state_dict(state['optimizer'])
        for name, rng in self.rng.items():
            rng.bit_generator.state = state['rng'][name]
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
        self.start_step = state['step']
        self.curve = state['curve']
        self.elapsed_previous = state['elapsed_seconds']
        self.committed_artifacts = dict(state['committed_artifacts'])
        recovery = self.root / 'recovery' / (str(time.time_ns()) + '-' + str(os.getpid()))
        recovery.mkdir(parents=True)
        for name, receipt in state['log_prefixes'].items():
            content = (self.root / name).read_bytes() if (self.root / name).exists() else b''
            if hashlib.sha256(content[:receipt['bytes']]).hexdigest() != receipt['sha256']:
                raise ValueError('Committed log prefix mismatch: ' + name)
        for name, receipt in state['log_prefixes'].items():
            source = self.root / name
            content = source.read_bytes() if source.exists() else b''
            tail = content[receipt['bytes']:]
            if tail:
                (recovery / name).write_bytes(tail)
                temporary = source.with_suffix('.recovering')
                temporary.write_bytes(content[:receipt['bytes']])
                temporary.replace(source)
        for directory, prefix, extension in (('fits', 'step-', 'npz'), ('checkpoints', 'step-', 'pt'),
                ('audits', 'through-', 'npz'), ('mining-audits', 'through-', 'npz'), ('k1', 'step-', 'npz')):
            for source in (self.root / directory).glob(prefix + '*'):
                match = re.fullmatch(re.escape(prefix) + r'(\d{6})\.' + extension, source.name)
                if match is None or int(match.group(1)) > self.start_step:
                    target = recovery / directory / source.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source.rename(target)
        if (self.root / 'PAUSED.json').exists():
            (self.root / 'PAUSED.json').rename(recovery / 'PAUSED.json')
        write_json(recovery / 'resume.json', {'step': self.start_step, 'checkpoint_sha256': progress['checkpoint_sha256'],
                    'state_sha256': self.state_hash(), 'time': time.time()})

    def batch(self):
        started = time.monotonic()
        base_rows = (self.rng['base_queries'].random(96) * len(self.index)).astype(np.int64)
        aux_rows = (self.rng['aux_queries'].random(32) * len(self.bank['queries'])).astype(np.int64)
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

    def selection_metrics(self, step):
        from compositional_gda.full_validation import evaluate_panel
        entry = evaluate_panel(self.root / f'fits/step-{step:06d}.npz', self.metadata, step)
        self.curve.append(entry)

    def fit(self, step):
        super().fit(step)
        if step == 50000:
            self.model.eval()
            with torch.no_grad():
                anchors = self.tensor([row['anchors'][0] for row in self.metadata['k1_panel']])
                encoded = self.model.encode(anchors, self.relations[None, :].expand(32, -1))
                scores = [self.model.score(encoded, ids[None, :]).cpu().numpy()
                          for ids in self.tensor(self.metadata['candidate_ids']).split(2048)]
                atomic_savez(self.root / f'k1/step-{step:06d}.npz', raw=np.concatenate(scores, 1), empty=np.zeros(32, dtype=bool))
            self.model.train()
        if step % 1000 == 0:
            self.selection_metrics(step)
        path = self.root / f'checkpoints/step-{step:06d}.pt'
        state = torch.load(path, map_location=self.device, weights_only=False)
        committed = dict(self.committed_artifacts)
        for directory in ('fits', 'audits', 'mining-audits', 'k1'):
            for artifact in sorted((self.root / directory).glob('*.npz')):
                name = str(artifact.relative_to(self.root))
                if name not in committed:
                    committed[name] = sha(artifact)
        log_prefixes = {}
        for name in ('train.jsonl', 'mining.jsonl'):
            content = (self.root / name).read_bytes() if (self.root / name).exists() else b''
            log_prefixes[name] = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
        state.update({'log_prefixes': log_prefixes, 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [],
            'curve': self.curve, 'committed_artifacts': committed,
            'elapsed_seconds': self.elapsed_previous + time.monotonic() - self.segment_started})
        atomic_torch_save(path, state)
        self.committed_artifacts = committed
        write_json(self.root / 'progress.json', {'step': step, 'checkpoint': str(path.relative_to(self.root)),
            'checkpoint_sha256': sha(path), 'identity_sha256': self.identity_sha256, 'curve': self.curve,
            'elapsed_seconds': state['elapsed_seconds']})

    def run(self):
        if self.finished:
            return 0
        if not self.start_step and not (self.root / 'progress.json').exists():
            self.fit(0)
        for step in range(self.start_step + 1, 50001):
            self.update(step)
            if step % 1000 == 0 or self.stopping or time.monotonic() - self.segment_started >= self.deadline:
                self.fit(step)
                if step < 50000 and (self.stopping or time.monotonic() - self.segment_started >= self.deadline):
                    write_json(self.root / 'PAUSED.json', {'step': step, 'identity_sha256': self.identity_sha256})
                    return 75
        files = {str(path.relative_to(self.root)): sha(path) for path in sorted(self.root.rglob('*'))
                 if path.is_file() and path.name != 'COMPLETE.json'}
        write_json(self.root / 'COMPLETE.json', {'identity_sha256': self.identity_sha256,
            'status': 'complete', 'step': 50000, 'elapsed_seconds': self.elapsed_previous + time.monotonic() - self.segment_started,
            'artifacts': files})
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--deadline-seconds', type=float, default=12600)
    args = parser.parse_args()
    if not 0 < args.deadline_seconds <= 12600:
        raise ValueError('Deadline must be positive and at most12600 seconds')
    run_dir = Path(args.run_dir).resolve()
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with (run_dir.parent / (run_dir.name + '.trainer.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(3)
        raise SystemExit(FullModelHard(args).run())


if __name__ == '__main__':
    main()
