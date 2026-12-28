"""Freeze raw/calibrated display modes using existing full-cohort validation ranks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    assert config['source_sha256'] == sha(__file__)
    assert config['priority'] == ['H10', 'H1', 'MRR', 'retain_calibrated_on_exact_tie']
    for path, digest in config['hashes'].items():
        assert sha(path) == digest, path
    assert not args.out.exists()
    patients = json.loads(Path(config['patients']).read_text())
    cases = [row['case_id'] for row in patients]
    recoverable = np.asarray([tuple(row['causal_key']) in {tuple(v['key']) for v in row['variants']} for row in patients])
    assert len(cases) == 447 and int(recoverable.sum()) == 434
    selections = []
    for method in config['methods']:
        assert [row['mode'] for row in method['views']] == ['raw', 'fixedTRAIN']
        if method['method'] == 'Multihop':
            assert [row['model_binding']['head'] for row in method['views']] == ['raw500', 'cal1000']
            assert [row['model_binding']['step'] for row in method['views']] == [500, 1000]
        else:
            assert method['views'][0]['model_binding'] == method['views'][1]['model_binding']
        for aggregation in ['phenotype_alone', 'weighted_CADD']:
            candidates = []
            for view in method['views']:
                frozen = json.loads(Path(view['frozen_weight']).read_text())
                assert frozen['selection_split'] == 'VAL' and frozen['TEST_read'] is False
                assert frozen['model_binding'] == view['model_binding']
                weight = 1.0 if aggregation == 'phenotype_alone' else frozen['selected']['weight']
                archive = np.load(view['rank_curve'], allow_pickle=False)
                assert archive['cases'].tolist() == cases and np.array_equal(archive['recoverable'], recoverable)
                assert archive['ranks'].shape[1] == 447 and np.isnan(archive['ranks'][:, ~recoverable]).all()
                columns = [i for i, value in enumerate(archive['weights'].tolist()) if value == weight]
                assert len(columns) == 1
                ranks = archive['ranks'][columns[0], recoverable]
                assert np.isfinite(ranks).all() and np.all(ranks >= 1)
                h10, h1 = int(np.count_nonzero(ranks <= 10)), int(np.count_nonzero(ranks <= 1))
                candidates.append({'mode': view['mode'], 'suffix': '(r)' if view['mode'] == 'raw' else '(c)', 'model_binding': view['model_binding'], 'weight': weight, 'VAL': {'patients': 447, 'recoverable': 434, 'missing': 13, 'H10_count': h10, 'H1_count': h1, 'MRR': math.fsum(1 / float(rank) for rank in ranks) / 447, 'MR': math.fsum(float(rank) for rank in ranks) / 434}, 'rank_curve_sha256': sha(view['rank_curve']), 'rank_column': columns[0], 'rank_weight': weight, 'TEST_artifact_reference': view['TEST_artifacts'][aggregation]})
            chosen = max(candidates, key=lambda row: (row['VAL']['H10_count'], row['VAL']['H1_count'], row['VAL']['MRR'], row['mode'] == 'fixedTRAIN'))
            selections.append({'method': method['method'], 'aggregation': aggregation, 'selected': chosen, 'candidates': candidates, 'one_choice_for_all_strata_and_annotation_panels': True})
    result = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'selection_split': 'VAL', 'priority': config['priority'], 'new_weight_tuning': False, 'new_inference_or_training': False, 'TEST_metric_values_read': False, 'protocol_amendment_after_prior_TEST_reporting': True, 'preserve_original_raw_calibrated_tables': True, 'native_modes_pending_exact_VAL': True, 'agent_model': 'Not exposed in runtime metadata', 'selections': selections}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps([{'method': row['method'], 'aggregation': row['aggregation'], 'mode': row['selected']['mode'], 'weight': row['selected']['weight']} for row in selections], indent=2))


if __name__ == '__main__':
    main()
