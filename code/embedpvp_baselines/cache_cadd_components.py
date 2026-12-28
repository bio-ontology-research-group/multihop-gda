"""Cache native variant components and deterministic ranks without model inference."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_case(value):
    value = str(value).removeprefix('http://mowl.borg/')
    return value.replace('PAVS_', 'PAVS:', 1)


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
    assert config['score_variant'] in ('raw', 'fixedTRAIN')
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    native = config['inputs']['native_component_source']
    spec = importlib.util.spec_from_file_location('native_components', native['path'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    patients = json.loads(Path(config['inputs']['patient_metadata']['path']).read_text())
    count, expected_missing = {'VAL': (447, 13), 'TEST': (920, 16)}[config['split']]
    assert len(patients) == count
    cases = [row['case_id'] for row in patients]
    assert cases == sorted(cases) and len(set(cases)) == count
    if config['split'] == 'VAL':
        decision = json.loads(Path(config['inputs']['user_decision']['path']).read_text())
        weights = decision['weight_grid']
        assert decision['selection_priority'] == ['hits@10', 'hits@1', 'mrr']
    else:
        frozen = json.loads(Path(config['inputs']['frozen_weight']['path']).read_text())
        assert frozen['selection_split'] == 'VAL' and frozen['TEST_read'] is False
        assert frozen['method'] == config['method'] and frozen['score_variant'] == config['score_variant']
        assert frozen['model_binding'] == config['model_binding']
        weights = [frozen['selected']['weight']]
        if weights[0] != 1:
            weights.append(1.0)
    assert weights and all(0 <= weight <= 1 for weight in weights)
    with np.load(config['inputs']['gene_scores']['path'], allow_pickle=False) as archive:
        score_cases = [native_case(case) for case in archive[config['cases_key']]]
        genes = [str(gene).removeprefix('http://mowl.borg/') for gene in archive[config['genes_key']]]
        scores = archive[config['scores_key']].astype(np.float64)
    assert len(set(score_cases)) == len(score_cases) == count and set(score_cases) == set(cases)
    assert len(genes) == len(set(genes)) and scores.shape == (count, len(genes))
    assert np.isfinite(scores).all()
    score_index = {case: index for index, case in enumerate(score_cases)}
    args.out.mkdir(parents=True, exist_ok=False)
    ranks = np.full((len(weights), count), np.nan)
    recoverable = np.zeros(count, dtype=bool)
    components, offsets, variant_keys = [], [0], []
    fields = ['case_id', 'chrom', 'pos', 'ref', 'alt', 'entrez', 'MS_before_minmax', 'MS_missing', 'MS', 'CADD_input_MAX_PATH', 'CADD_missing', 'CADD_imputed', 'CADD']
    with gzip.open(args.out / 'components.tsv.gz', 'wt') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for index, patient in enumerate(patients):
            case = patient['case_id']
            item = patient['variants_source']
            assert sha(item['path']) == item['sha256']
            pool = module.load_case_variants(item['path'], 'MAX_PATH', strict=True)
            assert set(pool) == {tuple(row['key']) for row in patient['variants']}
            expected = {tuple(row['key']): set(map(str, row['gene_ids'])) for row in patient['variants']}
            assert all(rec['entrez'] == expected[key] for key, rec in pool.items())
            gp = {key: rec['gp'] for key, rec in pool.items()}
            table = {(case, gene): float(value) for gene, value in zip(genes, scores[score_index[case]])}
            module.attach_ms(pool, case, table, 'entrez_gene_id', missing='median')
            ms = {key: rec['ms'] for key, rec in pool.items()}
            module.normalise_gp(pool, missing='zero')
            module.normalise_ms(pool)
            keys = sorted(pool)
            matrix = np.asarray([[pool[key]['ms'], pool[key]['gp']] for key in keys], dtype=np.float64)
            assert np.isfinite(matrix).all()
            final_scores = np.asarray(weights)[:, None] * matrix[:, 0] + (1 - np.asarray(weights)[:, None]) * matrix[:, 1]
            target = tuple(patient['causal_key'])
            recoverable[index] = target in pool
            if recoverable[index]:
                target_scores = final_scores[:, keys.index(target)]
                ranks[:, index] = 1 + np.sum(final_scores > target_scores[:, None], axis=1) + (np.sum(final_scores == target_scores[:, None], axis=1) - 1) / 2
            components.append(final_scores)
            variant_keys.extend(json.dumps(key, separators=(',', ':')) for key in keys)
            offsets.append(offsets[-1] + len(keys))
            for key in keys:
                rec = pool[key]
                writer.writerow(dict(zip(fields, [case, *key, json.dumps(sorted(rec['entrez'])), repr(ms[key]), not rec['ms_known'], repr(rec['ms']), '' if gp[key] is None else repr(gp[key]), gp[key] is None, repr(rec['gp_imputed']), repr(rec['gp'])])))
    assert int((~recoverable).sum()) == expected_missing
    np.savez_compressed(args.out / 'rank-curve.npz', weights=weights, cases=cases, ranks=ranks, recoverable=recoverable)
    np.savez_compressed(args.out / 'final-variant-scores.npz', weights=weights, cases=cases, offsets=offsets, variant_keys=variant_keys, scores=np.concatenate(components, axis=1))
    (args.out / 'cases.json').write_text(json.dumps(cases) + '\n')
    (args.out / 'recoverable-cases.json').write_text(json.dumps([case for case, keep in zip(cases, recoverable) if keep]) + '\n')
    result = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'split': config['split'],
              'method': config['method'], 'score_variant': config['score_variant'], 'model_binding': config['model_binding'],
              'formula': 'w * MS + (1 - w) * CADD', 'cases': count, 'missing_targets': expected_missing,
              'normalization': {'MS': 'per_case_minmax', 'CADD': 'per_case_minmax', 'CADD_column': 'MAX_PATH', 'missing_MS': 'median_available_variant_MS', 'missing_CADD': 'zero_before_minmax'},
              'inputs': config['inputs'], 'files': {path.name: sha(path) for path in args.out.iterdir() if path.is_file()},
              'new_model_inference': False, 'TEST_selection': False, 'metrics_computed': False}
    (args.out / 'COMPLETE.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
