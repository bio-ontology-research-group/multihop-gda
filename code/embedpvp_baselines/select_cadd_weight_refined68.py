"""Freeze a CADD mixture weight using the approved validation-only metric order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


GRID = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.02, 0.021, 0.022, 0.023, 0.024, 0.025, 0.026, 0.027, 0.028, 0.029, 0.03, 0.031, 0.032, 0.033, 0.034, 0.035, 0.036, 0.037, 0.038, 0.039, 0.04, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.61, 0.7, 0.8, 0.9, 1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(weights, ranks, recoverable):
    """Use all447 patients for Hits/RR; absent targets have no rank or reciprocal rank."""
    assert np.array_equal(np.asarray(weights, dtype=np.float64), np.asarray(GRID))
    assert ranks.shape == (68, 447) and recoverable.shape == (447,)
    assert recoverable.dtype == np.dtype(bool) and int(recoverable.sum()) == 434
    assert np.isfinite(ranks[:, recoverable]).all() and np.all(ranks[:, recoverable] >= 1)
    assert np.isnan(ranks[:, ~recoverable]).all()
    curve = []
    for weight, row in zip(weights, ranks):
        known = row[recoverable]
        curve.append({'weight': float(weight), 'hits@10_count': int(np.count_nonzero(known <= 10)),
                      'hits@1_count': int(np.count_nonzero(known <= 1)),
                      'hits@10': float(np.count_nonzero(known <= 10) / 447),
                      'hits@1': float(np.count_nonzero(known <= 1) / 447),
                      'mrr': float(np.sum(1 / known) / 447), 'mr_recoverable': float(known.mean())})
    best = max(curve, key=lambda row: (row['hits@10_count'], row['hits@1_count'], row['mrr'], -row['weight']))
    return best, curve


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
    assert config['split'] == 'VAL' and config['score_variant'] in ('raw', 'fixedTRAIN')
    assert config['formula'] == 'w * MS + (1 - w) * CADD'
    assert config['selection_priority'] == ['hits@10', 'hits@1', 'mrr', 'lowest_weight']
    assert config['weights'] == GRID
    assert config['normalization'] == {'MS': 'per_case_minmax', 'CADD': 'per_case_minmax', 'CADD_column': 'MAX_PATH', 'missing_MS': 'median_available_variant_MS', 'missing_CADD': 'zero_before_minmax'}
    assert {'validation_rank_curve', 'validation_cases', 'recoverable_cases', 'rank_producer_review', 'cadd_components', 'phenotype_scores', 'user_decision'} <= set(config['inputs'])
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    with np.load(config['inputs']['validation_rank_curve']['path'], allow_pickle=False) as archive:
        cases = archive['cases'].tolist()
        assert len(cases) == len(set(cases)) == 447
        assert cases == json.loads(Path(config['inputs']['validation_cases']['path']).read_text())
        recoverable_cases = json.loads(Path(config['inputs']['recoverable_cases']['path']).read_text())
        assert len(recoverable_cases) == len(set(recoverable_cases)) == 434
        assert [case for case, keep in zip(cases, archive['recoverable']) if keep] == recoverable_cases
        best, curve = select(archive['weights'], archive['ranks'], archive['recoverable'])
    result = {'method': config['method'], 'score_variant': config['score_variant'],
              'model_binding': config['model_binding'], 'selection_split': 'VAL',
              'patients': 447, 'recoverable_patients': 434, 'missing_targets': 13,
              'formula': config['formula'], 'normalization': config['normalization'],
              'selection_priority': config['selection_priority'], 'selected': best, 'curve': curve,
              'config_sha256': sha(args.config), 'source_sha256': sha(__file__),
              'approval_sha256': sha(args.approval), 'TEST_read': False}
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
