"""Fixed paper INDIGENA training on audited clinical TRAIN-only PFS inputs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from pykeen.models import TransD
from pykeen.training import SLCWATrainingLoop
from pykeen.training.callbacks import StopperTrainingCallback, TrainingCallback
from pykeen.triples import TriplesFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import link_gda.pykeen_utils as native_stopper
from link_gda.calibration import standardize
from link_gda.evaluation import compare_vectorized


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def similarity_scores(model, rows, genes, profiles, entities, chunk_size):
    result = np.zeros((len(rows), len(genes)), dtype=np.float32)
    with torch.no_grad():
        embeddings = model.entity_representations[0](indices=None).detach()
        for begin in range(0, len(genes), chunk_size):
            group = genes[begin:begin + chunk_size]
            counts = [len(profiles.get(gene, [])) for gene in group]
            width = max(1, max(counts))
            padded = torch.zeros((len(group), width, embeddings.shape[1]), device=model.device)
            for index, gene in enumerate(group):
                ids = [entities[hp] for hp in profiles.get(gene, [])]
                if ids:
                    padded[index, :len(ids)] = embeddings[torch.tensor(ids, device=model.device)]
            count_tensor = torch.tensor(counts, dtype=torch.float32, device=model.device)
            for index, row in enumerate(rows):
                ids = [entities[hp] for hp in row['phenotypes']]
                if ids:
                    query = embeddings[torch.tensor(ids, device=model.device)]
                    result[index, begin:begin + len(group)] = compare_vectorized(padded, query, count_tensor, criterion='bma').cpu().numpy()
    assert np.isfinite(result).all()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    assert approval['root_GO'] is True and approval['config_sha256'] == sha(args.config) and approval['source_sha256'] == sha(Path(__file__))
    assert config['selection_domain_frozen'] is True
    assert config['embedding_dim'] == 400 and config['batch_size'] == 65536 and config['learning_rate'] == .001
    assert config['maximum_epochs'] == 1000 and config['validation_every_epochs'] == 20 and config['tolerance'] == 15
    assert torch.__version__ == config['runtime']['torch'] and importlib.metadata.version('pykeen') == config['runtime']['pykeen']
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    for path, digest in config['source_hashes'].items():
        assert sha(path) == digest, path
    if args.resume:
        assert args.out.is_dir()
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    paths = {name: Path(item['path']) for name, item in config['inputs'].items()}
    vocab = json.loads(paths['vocabulary'].read_text())
    genes = json.loads(paths['candidates'].read_text())
    validation_all = json.loads(paths['validation'].read_text())
    profiles = json.loads(paths['gene_phenotypes'].read_text())
    assert len(validation_all) == 447 and len(set(row['case_id'] for row in validation_all)) == 447
    assert config['selection_domain'] == 'native_phenotype_annotated_14242'
    assert len(genes) == 14242
    validation = [row for row in validation_all if row['target_gene'] in genes]
    excluded = [row['case_id'] for row in validation_all if row['target_gene'] not in genes]
    assert len(validation) == 434 and excluded == config['selection_excluded_case_ids']
    factory = TriplesFactory(torch.as_tensor(np.load(paths['triples'], allow_pickle=False), dtype=torch.long), entity_to_id=vocab['entities'], relation_to_id=vocab['relations'], create_inverse_triples=True)
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = TransD(triples_factory=factory, embedding_dim=400, relation_dim=400, random_seed=seed).to(config['device'])
    optimizer = torch.optim.Adam(params=model.get_grad_params(), lr=.001)
    loop = SLCWATrainingLoop(model=model, triples_factory=factory, optimizer=optimizer, negative_sampler_kwargs={'num_negs_per_pos': 1})
    identity = {'config_sha256': sha(args.config), 'source_sha256': sha(Path(__file__)), 'entity_to_id': vocab['entities'], 'relation_to_id': vocab['relations'], 'runtime': config['runtime'], 'source_hashes': config['source_hashes']}
    if args.resume:
        assert json.loads((args.out / 'IDENTITY.json').read_text()) == identity
    else:
        write(args.out / 'IDENTITY.json', identity)
    write(args.out / 'SELECTION-COVERAGE.json', {'VAL_patients': 447, 'selection_patients': len(validation), 'excluded_unannotated_target_patients': excluded, 'final_benchmark_patients_retained': 447, 'final_missing_gene_policy': 'frozen_perpatient_variant_median_fallback; no patient exclusion'})
    evaluation_count = 0

    def clinical_evaluator(**kwargs):
        nonlocal evaluation_count
        evaluation_count += 1
        raw = similarity_scores(model, validation, genes, profiles, vocab['entities'], config['scoring_gene_chunk'])
        values = standardize(raw, [row['case_id'] for row in validation], unit='disease')
        columns = {gene: index for index, gene in enumerate(genes)}
        ranks = []
        for scores, row in zip(values, validation):
            target = scores[columns[row['target_gene']]]
            ranks.append(1 + int(np.count_nonzero(scores > target)) + (int(np.count_nonzero(scores == target)) - 1) / 2)
        archive = args.out / ('validation-epoch-%04d.npz' % loop._epoch)
        assert not archive.exists()
        np.savez_compressed(archive, scores=raw, cases=[row['case_id'] for row in validation], genes=genes, ranks=ranks)
        metrics = {'mr': float(np.mean(ranks))}
        write(archive.with_suffix('.json'), {'epoch': loop._epoch, 'calibrated_validation_gene_mr': metrics['mr'], 'scores_sha256': sha(archive), 'selection_domain': config['selection_domain']})
        return metrics, metrics

    native_stopper.evaluate_by_similarity = clinical_evaluator
    stopper = native_stopper.ValidationStopper(model, factory, config['experiment_id'], pd.DataFrame({'Disease': [r['case_id'] for r in validation], 'Gene': [r['target_gene'] for r in validation]}), profiles, {}, genes, 15, str(args.out / 'best-model.pt'), use_graph=False, calibrate=True, calibration_unit='disease')
    stopper.state_path = str(args.out / 'selection-state.json')
    state_path = args.out / 'training-state.pt'
    if args.resume:
        committed = json.loads((args.out / 'STATE.json').read_text())
        assert committed['sha256'] == sha(state_path) and committed['config_sha256'] == identity['config_sha256'] and committed['source_sha256'] == identity['source_sha256']
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        assert saved['matched_identity'] == identity
        assert saved['epoch'] == committed['epoch'] >= 1
        for key, value in saved['matched_stopper'].items():
            setattr(stopper, key, value)
        evaluation_count = saved['matched_evaluation_count']
        recovery = args.out / ('recovery-' + str(time.time_ns()))
        recovery.mkdir()
        for path in list(args.out.glob('validation-epoch-*')):
            if int(path.stem.rsplit('-', 1)[1]) > saved['epoch']:
                path.rename(recovery / path.name)
        best = args.out / 'best-model.pt'
        if best.exists():
            best.rename(recovery / best.name)
        if saved['matched_best_model'] is not None:
            torch.save(saved['matched_best_model'], best)
        log = args.out / 'epochs.jsonl'
        if log.exists():
            previous = log.read_text()
            (recovery / log.name).write_text(previous)
            log.write_text(''.join(line + '\n' for line in previous.splitlines() if json.loads(line)['epoch'] <= saved['epoch']))
        loop._load_state(path=state_path, triples_factory=factory)
        assert loop._epoch == saved['epoch']
        del saved

    def save_state():
        temporary = args.out / 'training-state.tmp'
        loop._save_state(path=temporary, triples_factory=factory)
        state = torch.load(temporary, map_location='cpu', weights_only=False)
        state['matched_identity'] = identity
        state['matched_stopper'] = {key: getattr(stopper, key, None) for key in stopper._STATE_FIELDS}
        state['matched_evaluation_count'] = evaluation_count
        best = args.out / 'best-model.pt'
        state['matched_best_model'] = torch.load(best, map_location='cpu', weights_only=False) if best.exists() else None
        torch.save(state, temporary)
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, state_path)
        write(args.out / 'STATE.json', {'epoch': loop._epoch, 'sha256': sha(state_path), 'config_sha256': identity['config_sha256'], 'source_sha256': identity['source_sha256']})

    class Commit(TrainingCallback):
        def post_epoch(self, epoch, epoch_loss, **kwargs):
            if epoch == 1 or epoch % 20 == 0:
                save_state()

    class Timing(TrainingCallback):
        def __init__(self):
            super().__init__()
            self.begun = time.monotonic()
            self.previous = self.begun

        def post_epoch(self, epoch, epoch_loss, **kwargs):
            now = time.monotonic()
            record = {'epoch': epoch, 'loss': float(epoch_loss), 'seconds_since_previous_epoch': now - self.previous, 'elapsed_seconds': now - self.begun, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()}
            assert np.isfinite(record['loss'])
            with (args.out / 'epochs.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            write(args.out / 'progress.json', record)
            print(json.dumps(record), flush=True)
            self.previous = now

    callback = StopperTrainingCallback(stopper=stopper, triples_factory=factory, best_epoch_model_file_path=str(args.out / 'best-model.pt'))
    loop.train(triples_factory=factory, num_epochs=1000, batch_size=65536, callbacks=[Timing(), callback, Commit()], continue_training=args.resume)
    save_state()
    assert (args.out / 'best-model.pt').exists()
    write(args.out / 'COMPLETE.json', {'config_sha256': sha(args.config), 'source_sha256': sha(Path(__file__)), 'best_model_sha256': sha(args.out / 'best-model.pt'), 'selection_state': json.loads((args.out / 'selection-state.json').read_text()), 'validation_evaluations': evaluation_count, 'TEST_access': False, 'inference_still_required': True})


if __name__ == '__main__':
    main()
