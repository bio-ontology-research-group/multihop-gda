"""Select one frozen aggregation per method from validation ranks only."""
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
    assert sha(__file__) == config['source_sha256'] and not args.out.exists()
    assert config['aggregation_order'] == ['weighted_CADD', 'PHIVE', 'mouseHiPhive']
    for path, digest in config['hashes'].items():
        assert sha(path) == digest, path
    assert config['patients'] in config['hashes']
    patients = json.loads(Path(config['patients']).read_text())
    cases = [p['case_id'] for p in patients]
    mask = np.asarray([tuple(p['causal_key']) in {tuple(v['key']) for v in p['variants']} for p in patients])
    assert len(cases) == len(set(cases)) == 447 and mask.sum() == 434
    assert len(config['methods']) == 6
    selections = []
    for method in config['methods']:
        assert [c['aggregation'] for c in method['candidates']] == config['aggregation_order']
        candidates = []
        for candidate in method['candidates']:
            assert candidate['mode_manifest'] in config['hashes'] and candidate['rank_path'] in config['hashes']
            frozen = json.loads(Path(candidate['mode_manifest']).read_text())
            matches = [s for s in frozen['selections'] if s['method'] == candidate['manifest_method'] and s['aggregation'] == candidate['aggregation']]
            assert len(matches) == 1 and matches[0]['selected'] == candidate['frozen_selected']
            selected = candidate['frozen_selected']
            if method['method'] == 'Multihop-GDA':
                assert (selected['mode'], selected['model_binding']['head'], selected['model_binding']['step']) in [('raw', 'raw500', 500), ('fixedTRAIN', 'cal1000', 1000)]
            if candidate['aggregation'] == 'weighted_CADD':
                z = np.load(candidate['rank_path'], allow_pickle=False)
                assert z['cases'].tolist() == cases and np.array_equal(z['recoverable'], mask)
                assert z['ranks'].shape[1] == 447
                assert float(z['weights'][selected['rank_column']]) == selected['weight']
                ranks = z['ranks'][selected['rank_column']]
                assert np.isnan(ranks[~mask]).all()
            else:
                d = json.loads(Path(candidate['rank_path']).read_text())
                assert d['arm'] == selected['VAL_arm']
                assert [r['case_id'] for r in d['records']] == cases
                assert all((r['rank'] is not None) == bool(present) for r, present in zip(d['records'], mask))
                ranks = np.asarray([np.nan if r['rank'] is None else r['rank'] for r in d['records']])
            values = ranks[mask]
            assert np.isfinite(values).all() and np.all(values >= 1)
            stats = {'patients': 447, 'recoverable': 434, 'missing': 13, 'H10_count': int(np.count_nonzero(values <= 10)), 'H1_count': int(np.count_nonzero(values <= 1)), 'MRR': math.fsum(1 / float(v) for v in values) / 447, 'MR': math.fsum(float(v) for v in values) / 434}
            assert stats == selected['VAL']
            label = 'weighted' if candidate['aggregation'] == 'weighted_CADD' else 'PHIVE' if candidate['aggregation'] == 'PHIVE' else 'HiPhive'
            candidates.append({'aggregation': candidate['aggregation'], 'label': '(' + ('r' if selected['mode'] == 'raw' else 'c') + ',' + label + ')', 'mode': selected['mode'], 'VAL': stats, 'frozen_pipeline': selected, 'rank_sha256': sha(candidate['rank_path'])})
        chosen = max(candidates, key=lambda c: (c['VAL']['H10_count'], c['VAL']['H1_count'], c['VAL']['MRR']))
        selections.append({'method': method['method'], 'selected': chosen, 'candidates': candidates, 'same_choice_all_TEST_strata': True})
    output = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'selection_split': 'VAL', 'priority': ['H10', 'H1', 'MRR'], 'exact_tie_order': config['aggregation_order'], 'TEST_values_read': False, 'additional_post_TEST_reporting_protocol_amendment': True, 'new_weight_tuning': False, 'new_training': False, 'preserve_existing_tables_and_choices': True, 'selections': selections}
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps([{'method': s['method'], 'label': s['selected']['label'], 'H10_count': s['selected']['VAL']['H10_count']} for s in selections], indent=2))


if __name__ == '__main__':
    main()
