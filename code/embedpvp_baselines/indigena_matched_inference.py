"""Export selected clinical INDIGENA BMA and fixed-TRAIN calibrated scores."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from pykeen.models import TransD
from pykeen.triples import TriplesFactory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indigena_matched import similarity_scores


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    assert approval['root_GO'] and approval['config_sha256'] == sha(args.config) and approval['source_sha256'] == sha(Path(__file__))
    runtime = {'torch': torch.__version__, 'pykeen': importlib.metadata.version('pykeen'), 'numpy': np.__version__}
    assert runtime['torch'] == config['runtime']['torch'] and runtime['pykeen'] == config['runtime']['pykeen']
    for path, digest in config['files'].items():
        assert sha(path) == digest, path
    args.out.mkdir(parents=True, exist_ok=False)
    paths = config['inputs']
    vocab = json.loads(Path(paths['vocabulary']).read_text())
    profiles = json.loads(Path(paths['gene_phenotypes']).read_text())
    genes = Path(paths['candidate_genes']).read_text().splitlines()
    assert len(genes) == len(set(genes)) == 784 and set(genes) <= set(profiles)
    train = json.loads(Path(paths['train']).read_text())
    assert len(train) == len({r['case_id'] for r in train}) == 2450
    factory = TriplesFactory(torch.as_tensor(np.load(paths['triples'], allow_pickle=False), dtype=torch.long), entity_to_id=vocab['entities'], relation_to_id=vocab['relations'], create_inverse_triples=True)
    model = TransD(triples_factory=factory, embedding_dim=400, relation_dim=400, random_seed=0).to('cuda:0')
    model.load_state_dict(torch.load(paths['checkpoint'], map_location='cpu', weights_only=False))
    model.eval()
    checkpoint = sha(paths['checkpoint'])
    reference_parts = []
    begun = time.monotonic()
    for start in range(0, len(train), 128):
        value = similarity_scores(model, train[start:start + 128], genes, profiles, vocab['entities'], 256)
        reference_parts.append(value)
        write(args.out / 'progress.json', {'stage': 'TRAIN', 'cases_complete': min(start + 128, 2450), 'elapsed_seconds': time.monotonic() - begun})
    reference = np.concatenate(reference_parts).astype(np.float64)
    mean, std = reference.mean(0), reference.std(0, ddof=0)
    np.savez_compressed(args.out / 'reference.npz', scores=reference, cases=[r['case_id'] for r in train], genes=genes, mean=mean, std=std)
    receipts = {}
    for split, count in [('val', 447), ('test', 920)]:
        rows = json.loads(Path(paths[split]).read_text())
        assert len(rows) == len({r['case_id'] for r in rows}) == count
        raw = similarity_scores(model, rows, genes, profiles, vocab['entities'], 256).astype(np.float64)
        calibrated = (raw - mean) / (std + 1e-12)
        assert np.isfinite(calibrated).all()
        destination = args.out / (split + '.npz')
        np.savez_compressed(destination, raw=raw, calibrated=calibrated, cases=[r['case_id'].split('/')[-1].replace('_', ':', 1) for r in rows], genes=genes, mean=mean, std=std)
        receipts[split] = {'path': str(destination), 'sha256': sha(destination), 'cases': count, 'genes': 784}
    write(args.out / 'COMPLETE.json', {'config_sha256': sha(args.config), 'source_sha256': sha(Path(__file__)), 'checkpoint_sha256': checkpoint, 'reference_sha256': sha(args.out / 'reference.npz'), 'TRAIN_cases': 2450, 'native_phenotype_pool': 14242, 'export_gene_domain': '784existing_patient_candidate_genes_with_nativeMPannotations; no extra genes scored', 'all_patients_retained': True, 'outputs': receipts, 'elapsed_seconds': time.monotonic() - begun, 'runtime': runtime, 'metrics_computed': False, 'TEST_selection': False})


if __name__ == '__main__':
    main()
