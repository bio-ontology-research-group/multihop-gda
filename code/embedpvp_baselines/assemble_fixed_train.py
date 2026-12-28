"""Attach hash-bound TRAIN population moments to saved clinical raw scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    assert approval['root_GO'] is True and approval['config_sha256'] == sha(args.config)
    assert approval['source_sha256'] == sha(__file__)
    assert config['split'] in ('VAL', 'TEST')
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    with np.load(config['inputs']['raw']['path'], allow_pickle=False) as raw:
        values, cases, genes = raw['raw'], raw['cases'], raw['genes']
    with np.load(config['inputs']['TRAIN_reference']['path'], allow_pickle=False) as reference:
        reference_values = reference['reference']
        reference_cases = reference['reference_cases']
        assert np.array_equal(genes, reference['genes'])
        mean = reference_values.astype(np.float64).mean(axis=0)
        std = reference_values.astype(np.float64).std(axis=0, ddof=0)
        assert np.array_equal(mean, reference['mean']) and np.array_equal(std, reference['std'])
    expected = json.loads(Path(config['inputs']['expected_cases']['path']).read_text())
    expected_train = json.loads(Path(config['inputs']['expected_TRAIN_cases']['path']).read_text())
    assert cases.tolist() == expected and reference_cases.tolist() == expected_train
    count = {'VAL': 447, 'TEST': 920}[config['split']]
    assert len(cases) == len(set(cases.tolist())) == count
    assert len(reference_cases) == len(set(reference_cases.tolist())) == 2450
    assert not set(cases.tolist()) & set(reference_cases.tolist())
    assert values.shape == (count, len(genes)) and reference_values.shape == (2450, len(genes))
    assert np.isfinite(values).all() and np.isfinite(reference_values).all()
    fixed = (values.astype(np.float64) - mean) / (std + 1e-12)
    assert np.isfinite(fixed).all()
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / 'scores.npz', raw=values, fixedTRAIN=fixed, cases=cases, genes=genes,
                        mean=mean, std=std, reference_cases=reference_cases)
    (args.out / 'COMPLETE.json').write_text(json.dumps({'method': config['method'], 'split': config['split'],
        'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'inputs': config['inputs'],
        'scores_sha256': sha(args.out / 'scores.npz'), 'ddof': 0, 'epsilon': 1e-12,
        'shape': list(values.shape), 'metrics': False, 'new_inference': False}, indent=2) + '\n')


if __name__ == '__main__':
    main()
