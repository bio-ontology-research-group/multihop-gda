"""Summarize one frozen TEST weight from retained patient-variant ranks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(ranks, present):
    known = ranks[present]
    assert len(ranks) and len(known) and np.isfinite(known).all() and np.all(known >= 1)
    assert np.isnan(ranks[~present]).all()
    return {'patients': len(ranks), 'recoverable_patients': int(present.sum()), 'missing_targets': int((~present).sum()),
            'end_to_end': {'hits@10': float(np.count_nonzero(known <= 10) / len(ranks)),
                          'hits@1': float(np.count_nonzero(known <= 1) / len(ranks)),
                          'mrr': float(np.sum(1 / known) / len(ranks)), 'mr': float(known.mean())},
            'recoverable_ranking_panel': {'hits@10': float(np.mean(known <= 10)), 'hits@1': float(np.mean(known <= 1)),
                                          'mrr': float(np.mean(1 / known)), 'mr': float(known.mean())},
            'mean_rank_scope': 'recoverable_patients_only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    assert approval['root_GO'] is True and approval['config_sha256'] == sha(args.config)
    assert approval['source_sha256'] == sha(__file__) and config['split'] == 'TEST'
    assert config['rule'] in ('without_CADD', 'with_CADD')
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    weight = json.loads(Path(config['inputs']['frozen_weight']['path']).read_text())
    assert weight['selection_split'] == 'VAL' and weight['TEST_read'] is False
    assert weight['method'] == config['method'] and weight['score_variant'] == config['score_variant']
    assert weight['model_binding'] == config['model_binding']
    patients = json.loads(Path(config['inputs']['patient_metadata']['path']).read_text())
    with np.load(config['inputs']['rank_curve']['path'], allow_pickle=False) as archive:
        cases, ranks, present = archive['cases'].tolist(), archive['ranks'], archive['recoverable']
        weights = archive['weights'].tolist()
        expected_weights = [weight['selected']['weight']]
        if expected_weights[0] != 1:
            expected_weights.append(1.0)
        assert weights == expected_weights
    selected_weight = 1.0 if config['rule'] == 'without_CADD' else weight['selected']['weight']
    ranks = ranks[weights.index(selected_weight):weights.index(selected_weight) + 1]
    assert cases == [row['case_id'] for row in patients] and len(set(cases)) == 920
    assert ranks.shape == (1, 920) and present.dtype == np.dtype(bool) and int(present.sum()) == 904
    expected = [tuple(row['causal_key']) in {tuple(v['key']) for v in row['variants']} for row in patients]
    assert present.tolist() == expected
    assert {row['stratum'] for row in patients} == {'known_gene', 'novel_gene'}
    result = {'method': config['method'], 'score_variant': config['score_variant'], 'model_binding': config['model_binding'],
              'weight': selected_weight, 'rule': config['rule'], 'selection_split': 'VAL', 'evaluation_split': 'TEST',
              'all_patients': summarize(ranks[0], present), 'config_sha256': sha(args.config), 'source_sha256': sha(__file__),
              'frozen_weight_sha256': sha(config['inputs']['frozen_weight']['path']), 'TEST_selection': False}
    for label in ('known_gene', 'novel_gene'):
        selected = np.asarray([row['stratum'] == label for row in patients])
        result[label] = summarize(ranks[0, selected], present[selected])
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'ranks.tsv').open('x') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['case_id', 'stratum', 'recoverable', 'rank', 'reciprocal_rank', 'hits@10', 'hits@1'])
        for patient, value, keep in zip(patients, ranks[0], present):
            writer.writerow([patient['case_id'], patient['stratum'], bool(keep), float(value) if keep else '', float(1 / value) if keep else 0.0, bool(keep and value <= 10), bool(keep and value <= 1)])
    result['ranks_sha256'] = sha(args.out / 'ranks.tsv')
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
