"""Freeze native PHIVE and mouseHiPhive raw/calibrated modes from accepted VAL ranks."""
import argparse
import hashlib
import json
import math
from pathlib import Path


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
    assert config['terminal_review'] in config['hashes'] and config['patients'] in config['hashes']
    accepted = json.loads(Path(config['terminal_review']).read_text())
    assert accepted.get('passed') is True or accepted.get('status') == 'PASS'
    patients = json.loads(Path(config['patients']).read_text())
    cases = [row['case_id'] for row in patients]
    recoverable = [tuple(row['causal_key']) in {tuple(v['key']) for v in row['variants']} for row in patients]
    assert len(cases) == len(set(cases)) == 447 and sum(recoverable) == 434
    assert len(config['methods']) == 6
    assert {m['method'] for m in config['methods']} == {'Resnik-BMA', 'Lin-BMA', 'SimGIC', 'INDIGENA', 'ULTRA', 'Multihop-GDA'}
    selections = []
    for method in config['methods']:
        assert [v['mode'] for v in method['views']] == ['raw', 'fixedTRAIN']
        if method['method'] == 'Multihop-GDA':
            assert [v['model_binding']['head'] for v in method['views']] == ['raw500', 'cal1000']
            assert [v['model_binding']['step'] for v in method['views']] == [500, 1000]
        else:
            assert method['views'][0]['model_binding'] == method['views'][1]['model_binding']
        for channel in ['phive', 'mouse']:
            candidates = []
            for view in method['views']:
                path = view['VAL_arms'][channel]
                assert str(path) in config['hashes']
                data = json.loads(Path(path).read_text())
                assert data['arm'] == view['arm_names'][channel]
                rows = data['records']
                assert [r['case_id'] for r in rows] == cases
                ranks = []
                for patient, row, present in zip(patients, rows, recoverable):
                    assert row['pool_size'] == len({tuple(v['key']) for v in patient['variants']})
                    assert row['stratum'] == patient['stratum']
                    if present:
                        rank = row['rank']
                        assert isinstance(rank, (int, float)) and not isinstance(rank, bool)
                        assert math.isfinite(rank) and 1 <= rank <= row['pool_size']
                        ranks.append(float(rank))
                    else:
                        assert row['rank'] is None
                h10 = sum(rank <= 10 for rank in ranks)
                h1 = sum(rank <= 1 for rank in ranks)
                candidates.append({'mode': view['mode'], 'suffix': '(r)' if view['mode'] == 'raw' else '(c)', 'model_binding': view['model_binding'], 'VAL': {'patients': 447, 'recoverable': 434, 'missing': 13, 'H10_count': h10, 'H1_count': h1, 'MRR': math.fsum(1 / rank for rank in ranks) / 447, 'MR': math.fsum(ranks) / 434}, 'VAL_arm': data['arm'], 'VAL_rank_artifact': str(path), 'VAL_rank_sha256': sha(path), 'TEST_artifact_reference': view['TEST_artifacts'][channel]})
            chosen = max(candidates, key=lambda row: (row['VAL']['H10_count'], row['VAL']['H1_count'], row['VAL']['MRR'], row['mode'] == 'fixedTRAIN'))
            selections.append({'method': method['method'], 'aggregation': 'PHIVE' if channel == 'phive' else 'mouseHiPhive', 'selected': chosen, 'candidates': candidates, 'one_choice_for_all_strata_and_annotation_panels': True})
    result = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'selection_split': 'VAL', 'priority': config['priority'], 'new_weight_tuning': False, 'TEST_metric_values_read': False, 'protocol_amendment_after_prior_TEST_reporting': True, 'preserve_original_raw_calibrated_tables': True, 'selections': selections}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps([{'method': r['method'], 'aggregation': r['aggregation'], 'mode': r['selected']['mode']} for r in selections], indent=2))


if __name__ == '__main__':
    main()
