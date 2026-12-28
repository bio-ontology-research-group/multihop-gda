"""Replay declared CADD weights from retained normalized variant components."""
import argparse
import csv
import gzip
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
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    patients = json.loads(Path(config['inputs']['patient_metadata']['path']).read_text())
    expected_count, expected_present = {'VAL': (447, 434), 'TEST': (920, 904)}[config['split']]
    cases = [row['case_id'] for row in patients]
    assert len(cases) == len(set(cases)) == expected_count and cases == sorted(cases)
    if config['split'] == 'VAL':
        decision = json.loads(Path(config['inputs']['user_decision']['path']).read_text())
        weights = decision['weight_grid']
        assert decision['selection_priority'] == ['hits@10', 'hits@1', 'mrr']
        assert len(weights) == 68 and weights == sorted(set(weights))
    else:
        frozen = json.loads(Path(config['inputs']['frozen_weight']['path']).read_text())
        assert frozen['selection_split'] == 'VAL' and frozen['TEST_read'] is False
        assert frozen['method'] == config['method'] and frozen['score_variant'] == config['score_variant']
        assert frozen['model_binding'] == config['model_binding']
        weights = [frozen['selected']['weight']]
        if weights[0] != 1:
            weights.append(1.0)
    assert all(0 <= weight <= 1 for weight in weights)
    groups = {case: [] for case in cases}
    with gzip.open(config['inputs']['normalized_components']['path'], 'rt') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            key = (row['chrom'], row['pos'], row['ref'], row['alt'])
            groups[row['case_id']].append((key, float(row['MS']), float(row['CADD'])))
    ranks = np.full((len(weights), expected_count), np.nan, dtype=np.float64)
    present = np.zeros(expected_count, dtype=bool)
    arrays, offsets, variant_keys = [], [0], []
    for index, patient in enumerate(patients):
        rows = groups[patient['case_id']]
        keys = [row[0] for row in rows]
        assert keys == sorted(keys) and len(keys) == len(set(keys))
        assert set(keys) == {tuple(row['key']) for row in patient['variants']}
        components = np.asarray([[row[1], row[2]] for row in rows], dtype=np.float64)
        assert np.isfinite(components).all() and np.all((components >= 0) & (components <= 1))
        scores = np.asarray(weights)[:, None] * components[:, 0] + (1 - np.asarray(weights)[:, None]) * components[:, 1]
        target = tuple(patient['causal_key'])
        present[index] = target in keys
        if present[index]:
            target_score = scores[:, keys.index(target)]
            ranks[:, index] = 1 + np.sum(scores > target_score[:, None], axis=1) + (np.sum(scores == target_score[:, None], axis=1) - 1) / 2
        arrays.append(scores)
        offsets.append(offsets[-1] + len(keys))
        variant_keys.extend(json.dumps(key, separators=(',', ':')) for key in keys)
    assert int(present.sum()) == expected_present
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / 'rank-curve.npz', weights=weights, cases=cases, ranks=ranks, recoverable=present)
    np.savez_compressed(args.out / 'final-variant-scores.npz', weights=weights, cases=cases, offsets=offsets, variant_keys=variant_keys, scores=np.concatenate(arrays, axis=1))
    (args.out / 'cases.json').write_text(json.dumps(cases) + '\n')
    (args.out / 'recoverable-cases.json').write_text(json.dumps([case for case, keep in zip(cases, present) if keep]) + '\n')
    result = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'split': config['split'],
              'method': config['method'], 'score_variant': config['score_variant'], 'model_binding': config['model_binding'],
              'formula': 'w * MS + (1 - w) * CADD', 'cases': expected_count, 'missing_targets': expected_count - expected_present,
              'inputs': config['inputs'], 'files': {path.name: sha(path) for path in args.out.iterdir()},
              'new_model_inference': False, 'TEST_selection': False, 'metrics_computed': False}
    (args.out / 'COMPLETE.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
