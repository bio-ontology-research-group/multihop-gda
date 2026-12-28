"""One bounded all-TRAIN profile study with immutable commits and full-state resume."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import sys
import time
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from compositional_gda.common import atomic_savez, atomic_torch_save, canonical_sha, read_json, sha, write_json
from compositional_gda.profile_pool_core import ProfileSampler, load_bank, initialize, update, pooled_scores, native_bma_scores, sensitivity
from compositional_gda.profile_pool_pilot import ProfilePoolPilot
from compositional_gda.full_validation import calibrate, metrics


class FullProfileSampler(ProfileSampler):
    """Resample uniform canonical source groups independently of all value draws."""
    def __init__(self, bank, pools):
        super().__init__(bank, pools)
        self.rng['profile_query'] = np.random.default_rng(905)

    def draw(self):
        base_ids = self.rng['base_query'].integers(len(self.bank['base_queries']), size=96)
        profile_ids = self.rng['profile_query'].integers(len(self.bank['profiles']), size=32)
        positive, negative, singleton_hp = [], [], []
        for index in base_ids:
            row = self.bank['base_queries'][int(index)]
            positive.append(row['answers'][int(self.rng['base_value'].integers(len(row['answers'])))])
            negative.append(self.base_negative(row))
        for index in profile_ids:
            row = self.bank['profiles'][int(index)]
            hp = row['profile'][int(self.rng['singleton'].integers(len(row['profile']))) ]
            gene = row['positive_ids'][int(self.rng['aux_value'].integers(len(row['positive_ids']))) ]
            singleton_hp.append(hp)
            positive.append(gene)
            negative.append(self.rng['aux_value'].choice(self.pools['hp_' + str(hp)], size=32, replace=True))
            self.positive_exposures[str(int(index))][str(gene)] += 1
        np.add.at(self.base_exposures, base_ids, 1)
        np.add.at(self.aux_exposures, profile_ids, 1)
        return base_ids, profile_ids, np.asarray(singleton_hp), np.asarray(positive), np.asarray(negative)


def validation_metrics(scores, bank):
    candidates = {gene: i for i, gene in enumerate(bank['gene_ids'])}
    result = {}
    for label, matrix in (('raw', scores.astype(np.float64)), ('calibrated', calibrate(scores))):
        ranks = []
        for row, answers in enumerate(bank['validation']['answers']):
            for gene in answers:
                value = matrix[row, candidates[gene]]
                ranks.append(float(1 + (matrix[row] > value).sum() + ((matrix[row] == value).sum() - 1) / 2))
        result[label] = metrics(ranks)
    return result


class FullProfileStudy:
    """Use the reviewed pooling model and loss while committing a larger query stream."""
    update = ProfilePoolPilot.update
    flush = ProfilePoolPilot.flush

    def __init__(self, config_path, output, deadline):
        self.verified_output = False
        self.config = read_json(config_path)
        self.output = Path(output)
        self.started = time.monotonic()
        self.deadline = deadline
        self.stop_requested = False
        self.step, self.elapsed_previous = 0, 0.
        self.artifacts, self.curve, self.pending = {}, [], []
        config = self.config
        if (config['mode'] not in ('pool', 'singleton') or config['updates'] != 50000
                or config['fit_every'] != 2000 or not 0 < deadline <= 12600):
            raise ValueError('Unreviewed full-study settings')
        required_sources = {'__init__.py','common.py','data.py','models.py','axiom_queries.py','axiom_model.py','axiom_pilot.py','profile_pool_prepare.py','profile_pool_model.py','profile_pool_core.py','profile_pool_pilot.py','profile_pool_full_prepare.py','profile_pool_full_train.py','full_validation.py'}
        if set(config['source_hashes']) != required_sources:
            raise ValueError('Required closed source set differs')
        for name, digest in config['source_hashes'].items():
            if sha(Path(__file__).with_name(name)) != digest:
                raise ValueError('Frozen source differs: ' + name)
        self.bank, self.pools = load_bank(config['bank'])
        if sha(Path(config['bank']) / 'COMPLETE.json') != config['bank_complete_sha256']:
            raise ValueError('Full bank differs')
        if self.bank['source_sha256'] != config['source_hashes']['profile_pool_full_prepare.py']:
            raise ValueError('Full bank construction source differs')
        if len(self.bank['profiles']) != 4804 or len(self.bank['validation']['profiles']) != 545:
            raise ValueError('Full cohort differs')
        self.model, self.optimizer = initialize(self.bank)
        self.sampler = FullProfileSampler(self.bank, self.pools)
        self.identity = {'format': 'all-TRAIN-profile-study-v1', 'config': config,
                         'bank_complete_sha256': config['bank_complete_sha256'], 'mode': config['mode'],
                         'sources': config['source_hashes'],
                         'torch': torch.__version__, 'numpy': np.__version__,
                         'python': sys.version, 'dim': 100, 'gamma': 20, 'alpha': .2, 'membership': 'disabled',
                         'optimizer': 'Adam', 'learning_rate': 1e-4, 'gradient_clipping': None,
                         'base_slots': 96, 'auxiliary_slots': 32, 'negative_count': 32,
                         'parameters': sum(p.numel() for p in self.model.parameters()),
                         'pool_parameters': sum(p.numel() for p in self.model.profile_pool.parameters()),
                         'training_query_count': 4804, 'known_query_gene_pairs': 5353,
                         'truth': self.bank['truth'], 'negative_policy': self.bank['negative_policy'],
                         'sampling': 'uniform4804 canonical groups with replacement; resample HP and known gene',
                         'rng_seeds': {'base_query': 901, 'base_value': 902, 'singleton': 903, 'aux_value': 904, 'profile_query': 905},
                         'loss': '.75 weighted common1p + .25 weighted empirical profile gene logistic',
                         'pool_active_in_training': config['mode'] == 'pool',
                         'primary': 'fixed final50000',
                         'selection': {'secondary': 'per-readout full545 validation', 'key': ['hits@10','hits@1','mrr','-mr'],
                                       'eligibility': 'H1/H10 at least ownstep0; earliest exact-key tie',
                                       'calibration': 'float64 shiftedLOO sqrt(maxvariance,0)+1e-12; unfiltered586association ranks'},
                         'resume': 'hash-bound optimizer/allfiveRNG/globalRNG/logprefix sampled-stream recovery; no bitwise CUDA guarantee; no extra wave automatic',
                         'allocation_policy': 'one initial allocation per arm; pause retains fullstate without automatic resubmission'}
        self.identity_sha = canonical_sha(self.identity)
        self.log = self.output / 'training.jsonl'
        self.finished = False
        if (self.output / 'COMPLETE.json').exists():
            complete = read_json(self.output / 'COMPLETE.json')
            if complete['identity_sha256'] != self.identity_sha or complete['step'] != 50000:
                raise ValueError('Finished identity differs')
            for name, digest in complete['artifacts'].items():
                if sha(self.output / name) != digest:
                    raise ValueError('Finished artifact differs: ' + name)
            self.finished = True
            return
        if (self.output / 'progress.json').exists():
            self.restore()
        else:
            self.output.mkdir(parents=True, exist_ok=True)
            if any(self.output.iterdir()):
                raise FileExistsError('Nonempty precommit output preserved')
            write_json(self.output / 'identity.json', self.identity)
            self.verified_output = True
        execution = self.output / 'executions' / (str(time.time_ns()) + '.json')
        execution.parent.mkdir(exist_ok=True)
        write_json(execution, {'GPU':torch.cuda.get_device_name(0),'device':'cuda:0','started':time.time(),'resume_step':self.step,'identity_sha256':self.identity_sha})
        self.artifacts[str(execution.relative_to(self.output))] = sha(execution)
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, self.stop)

    def stop(self, signum, frame):
        self.stop_requested = True

    def restore(self):
        if read_json(self.output / 'identity.json') != self.identity:
            raise ValueError('Resume identity mismatch')
        self.verified_output = True
        progress = read_json(self.output / 'progress.json')
        relative = Path(progress['checkpoint'])
        if relative.is_absolute() or '..' in relative.parts or sha(self.output / relative) != progress['checkpoint_sha256']:
            raise ValueError('Committed checkpoint mismatch')
        state = torch.load(self.output / relative, map_location='cpu', weights_only=False)
        if state['identity_sha256'] != self.identity_sha or state['step'] != progress['step']:
            raise ValueError('Checkpoint identity differs')
        for name, digest in state['committed_artifacts'].items():
            if sha(self.output / name) != digest:
                raise ValueError('Committed artifact mismatch: ' + name)
        content = self.log.read_bytes() if self.log.exists() else b''
        prefix = state['log_prefix']
        if hashlib.sha256(content[:prefix['bytes']]).hexdigest() != prefix['sha256']:
            raise ValueError('Committed log prefix mismatch')
        recovery = self.output / 'recovery' / str(time.time_ns())
        recovery.mkdir(parents=True)
        if content[prefix['bytes']:]:
            (recovery / 'training-tail.raw').write_bytes(content[prefix['bytes']:])
            temporary = self.log.with_suffix('.recovering')
            temporary.write_bytes(content[:prefix['bytes']])
            temporary.replace(self.log)
        for directory, expression in (('fits', r'step-(\d{6})\.npz'), ('checkpoints', r'step-(\d{6})\.pt'),
                                      ('audits', r'step-\d{6}-(\d{6})\.npz')):
            for path in (self.output / directory).glob('*'):
                match = re.fullmatch(expression, path.name)
                if match is None or int(match.group(1)) > state['step']:
                    target = recovery / directory / path.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.rename(target)
        if (self.output / 'PAUSED.json').exists():
            (self.output / 'PAUSED.json').rename(recovery / 'PAUSED.json')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        for name, rng in self.sampler.rng.items():
            rng.bit_generator.state = state['rng'][name]
        self.sampler.base_exposures = state['base_exposures']
        self.sampler.aux_exposures = state['aux_exposures']
        self.sampler.positive_exposures = state['positive_exposures']
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_global_rng'])
        self.step, self.curve = state['step'], state['curve']
        self.elapsed_previous = state['elapsed_seconds']
        self.artifacts = dict(state['committed_artifacts'])
        self.artifacts[str(relative)] = progress['checkpoint_sha256']
        write_json(self.output / 'curve.json', self.curve)

    @torch.no_grad()
    def fit(self):
        before = time.monotonic()
        train = [r['profile'] for r in self.bank['probe_profiles']]
        profiles = train + self.bank['validation']['profiles']
        score_parts, geometry_parts = [], []
        for start in range(0, len(profiles), 16):
            values, geometry = pooled_scores(self.model, self.bank, profiles[start:start+16], return_geometry=True)
            score_parts.append(values)
            geometry_parts.append(geometry)
        pooled = np.concatenate(score_parts)
        geometry = {key: np.concatenate([r[key] for r in geometry_parts]) for key in geometry_parts[0]}
        native = native_bma_scores(self.model, self.bank, profiles)
        arrays = {'train_pooled': pooled[:16], 'validation_pooled': pooled[16:],
                  'train_bma': native[:16], 'validation_bma': native[16:],
                  'query_center': geometry['center'], 'query_width': geometry['width'],
                  'pooled_center': geometry['pooled_center'], 'pooled_width': geometry['pooled_width']}
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise FloatingPointError('Nonfinite full validation fit')
        path = self.output / 'fits' / f'step-{self.step:06d}.npz'
        path.parent.mkdir(exist_ok=True)
        atomic_savez(path, **arrays)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        self.curve.append({'step': self.step, 'fit_seconds': time.monotonic()-before,
                           'elapsed_seconds': self.elapsed_previous+time.monotonic()-self.started,
                           'validation': {key: validation_metrics(arrays['validation_'+key], self.bank) for key in ('pooled','bma')},
                           'sensitivity': sensitivity(self.model, self.bank, train) if self.step in (0,50000) else None,
                           'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})

    def commit(self):
        self.flush()
        path = self.output / 'checkpoints' / f'step-{self.step:06d}.pt'
        if (self.output / 'progress.json').exists() and read_json(self.output / 'progress.json')['step'] == self.step:
            return
        content = self.log.read_bytes() if self.log.exists() else b''
        state = {'identity_sha256': self.identity_sha, 'step': self.step, 'model': self.model.state_dict(),
                 'optimizer': self.optimizer.state_dict(), 'rng': {k:v.bit_generator.state for k,v in self.sampler.rng.items()},
                 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                 'python_rng': random.getstate(), 'numpy_global_rng': np.random.get_state(),
                 'base_exposures': self.sampler.base_exposures, 'aux_exposures': self.sampler.aux_exposures,
                 'positive_exposures': self.sampler.positive_exposures, 'curve': self.curve,
                 'committed_artifacts': dict(self.artifacts), 'elapsed_seconds': self.elapsed_previous+time.monotonic()-self.started,
                 'log_prefix': {'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}}
        path.parent.mkdir(exist_ok=True)
        atomic_torch_save(path, state)
        self.artifacts[str(path.relative_to(self.output))] = sha(path)
        write_json(self.output / 'curve.json', self.curve)
        write_json(self.output / 'progress.json', {'step':self.step,'checkpoint':str(path.relative_to(self.output)),
                   'checkpoint_sha256':sha(path),'identity_sha256':self.identity_sha,'elapsed_seconds':state['elapsed_seconds'],'curve':self.curve})

    def select(self):
        result = {}
        scheduled = [row for row in self.curve if row['step'] % 2000 == 0]
        for readout in ('pooled','bma'):
            initial = scheduled[0]['validation'][readout]['calibrated']
            eligible = [r for r in scheduled if r['validation'][readout]['calibrated']['hits@1'] >= initial['hits@1']
                        and r['validation'][readout]['calibrated']['hits@10'] >= initial['hits@10']]
            def key(row):
                m = row['validation'][readout]['calibrated']
                return m['hits@10'],m['hits@1'],m['mrr'],-float(m['mr'])
            selected = max(eligible, key=key)
            result[readout] = {'step':selected['step'],'metrics':selected['validation'][readout],
                               'checkpoint':f"checkpoints/step-{selected['step']:06d}.pt"}
        return result

    def run(self):
        if self.finished:
            return 0
        if not (self.output / 'progress.json').exists():
            startup = time.monotonic()
            self.fit()
            self.commit()
            receipt = self.output/'startup-timing.json'
            write_json(receipt,{'step0_fit_seconds':self.curve[0]['fit_seconds'],'step0_fit_and_commit_seconds':time.monotonic()-startup})
            self.artifacts['startup-timing.json'] = sha(receipt)
            print(receipt.read_text(),flush=True)
        while self.step < 50000:
            if self.stop_requested or time.monotonic()-self.started >= self.deadline:
                self.commit()
                write_json(self.output/'PAUSED.json',{'step':self.step,'identity_sha256':self.identity_sha})
                return 75
            self.update()
            if self.step % 2000 == 0:
                self.fit()
                self.commit()
        write_json(self.output/'selection.json',self.select())
        for name in ('identity.json','curve.json','training.jsonl','selection.json'):
            self.artifacts[name] = sha(self.output/name)
        write_json(self.output/'COMPLETE.json',{'identity_sha256':self.identity_sha,'step':self.step,
                   'artifacts':self.artifacts,'elapsed_seconds':self.elapsed_previous+time.monotonic()-self.started,
                   'status':'complete','training_query_count':4804,'primary':'fixed final50000'})
        return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--deadline-seconds',type=float,default=12600)
    args=parser.parse_args()
    if args.device not in ('cuda','cuda:0'):
        raise ValueError('Only logical CUDA device0 is supported per Slurm task')
    output=Path(args.run_dir).absolute()
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/(output.name+'.trainer.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study = FullProfileStudy.__new__(FullProfileStudy)
        try:
            study.__init__(args.config,output,args.deadline_seconds)
            code = study.run()
        except BaseException as error:
            if getattr(study,'verified_output',False):
                write_json(output/'ATTENTION.json',{'error':repr(error),'time':time.time(),'identity_sha256':getattr(study,'identity_sha',None)})
            raise
        raise SystemExit(code)


if __name__=='__main__':
    main()
