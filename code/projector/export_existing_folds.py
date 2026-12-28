"""Reuse a Scala ontology bank and preserve the existing clinical fold partitions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compositional_gda.axiom_queries import canonical
from compositional_gda.epfo_projector import ast
from compositional_gda.common import sha, write_json

FIRST = {'P(Anchor)', 'P(I(Anchor,P(Anchor)))', 'P(I(Anchor,P(Anchor),P(Anchor)))'}


def scala_key(node):
    """Serialize the public Scala key format for the explicitly constructed clinical AST."""
    if node['op'] == 'Anchor':
        value = node['iri']
        return 'A' + str(len(value.encode('utf-16-le')) // 2) + ':' + value
    if node['op'] == 'P':
        value = node['role']
        return 'P' + str(len(value.encode('utf-16-le')) // 2) + ':' + value + scala_key(node['child'])
    children = sorted(node['children'], key=scala_key)
    return 'I' + str(len(children)) + ':' + ''.join(scala_key(child) for child in children)


def main():
    """Export existing source labels, never randomize clinical or ontology partitions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--common', required=True)
    parser.add_argument('--fold-root', required=True)
    parser.add_argument('--equivalent-copy-root')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    common, fold_root, output = map(Path, (args.common, args.fold_root, args.output))
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    complete = json.loads((common / 'COMPLETE.json').read_text())
    for name in ('all-queries.jsonl', 'filter-only-positives.jsonl', 'coverage.json', 'inventory.json'):
        assert sha(common / name) == complete['files'][name]
    output.mkdir(parents=True)
    common_selected, ontology_iris = [], set()
    with (common / 'all-queries.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['pattern'] in FIRST:
                common_selected.append(row['id'])
            def anchors(node):
                if node['op'] == 'Anchor':
                    return [node['iri']]
                if node['op'] == 'P':
                    return anchors(node['child'])
                return [value for child in node['children'] for value in anchors(child)]
            ontology_iris.update(anchors(row['query']))
            ontology_iris.update(row['asserted_answers'])
    write_json(output / 'shared-ontology-train.json', {
        'scope': 'shared TRAIN background for every existing clinical fold; NO ontology validation/test split',
        'query_ids': common_selected, 'all_groups': str((common / 'all-queries.jsonl').resolve()),
        'all_groups_sha256': sha(common / 'all-queries.jsonl'),
        'full_filter_only_groups': str((common / 'filter-only-positives.jsonl').resolve()),
        'full_filter_only_sha256': sha(common / 'filter-only-positives.jsonl'),
        'withdrawn_random_partitions': 'never read train/validation/test.json from the superseded attempt',
        'selected_patterns': sorted(FIRST)})
    coverage = json.loads((common / 'coverage.json').read_text())
    write_json(output / 'ontology-coverage.json', coverage)
    report, inputs = {}, {}
    folds = sorted(fold_root.glob('fold[0-9]*'), key=lambda p: int(p.name[4:]))
    for folder in folds:
        fold_output = output / folder.name
        fold_output.mkdir()
        paths = {split: folder / name for split, name in [('train', 'training.tsv'), ('validation', 'validation.tsv'), ('test', 'test.tsv')]}
        profiles_path = folder / 'profiles.json'
        missing = [str(path) for path in list(paths.values()) + [profiles_path] if not path.is_file()]
        if missing:
            report[folder.name] = {'status': 'missing_inputs', 'missing': missing}
            continue
        profiles = json.loads(profiles_path.read_text())
        inputs[str(profiles_path.resolve())] = sha(profiles_path)
        cases, rows_by_split, input_keys = {}, {}, {}
        disease_sets, split_genes = {}, {}
        for split, path in paths.items():
            digest = sha(path)
            inputs[str(path.resolve())] = digest
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream, delimiter='\t'))
            by_disease = {}
            for index, row in enumerate(rows):
                disease = row['Disease']
                gene = row['Gene']
                case = by_disease.setdefault(disease, {'disease': disease, 'genes': [], 'source_rows': []})
                case['genes'].append(gene)
                case['source_rows'].append({'row_index': index, 'tsv_line': index + 2, 'row_id': digest + ':' + str(index), 'gene': gene})
            exported = []
            input_keys[split] = defaultdict(set)
            for disease, case in by_disease.items():
                if disease not in profiles or not profiles[disease]:
                    raise ValueError('Missing/nonempty source profile: ' + disease)
                hp = profiles[disease]
                if any(not value.startswith('http://purl.obolibrary.org/obo/HP_') for value in hp):
                    raise ValueError('Non-HP source profile: ' + disease)
                original = {'op': 'P', 'role': 'associated_with', 'child': {'op': 'I', 'children': [
                    {'op': 'P', 'role': 'has_symptom', 'child': {'op': 'Anchor', 'iri': value}} for value in hp]}}
                query = ast(canonical(original))
                query_key = scala_key(query)
                ident = hashlib.sha256(query_key.encode()).hexdigest()
                input_keys[split][ident].add(disease)
                exported.append({'case_id': folder.name + ':' + split + ':' + disease, 'source_disease': disease,
                    'split': split, 'query_id': ident, 'canonical_key': query_key, 'query': query,
                    'original_ast': original, 'original_profile': hp,
                    'answers': sorted(set(case['genes'])), 'source_gene_occurrences': case['genes'],
                    'source_rows': case['source_rows'], 'source_tsv': str(path.resolve()), 'source_sha256': digest,
                    'semantics': 'one shared disease witness; direct AST roles; inverse traversal only in backend'})
            cases[split] = exported
            rows_by_split[split] = len(rows)
            disease_sets[split] = set(by_disease)
            split_genes[split] = set(row['Gene'] for row in rows)
            with (fold_output / (split + '-cases.jsonl')).open('w') as stream:
                for row in exported:
                    stream.write(json.dumps(row, sort_keys=True) + '\n')
        assert not disease_sets['train'] & (disease_sets['validation'] | disease_sets['test'])
        assert not ontology_iris & (disease_sets['validation'] | disease_sets['test'])
        train_groups = {}
        for row in cases['train']:
            group = train_groups.setdefault(row['query_id'], {'query_id': row['query_id'], 'canonical_key': row['canonical_key'],
                'query': row['query'], 'train_answers': set(), 'source_case_ids': []})
            group['train_answers'].update(row['answers'])
            group['source_case_ids'].append(row['case_id'])
        for group in train_groups.values():
            group['train_answers'] = sorted(group['train_answers'])
        write_json(fold_output / 'train-profile-groups.json', list(train_groups.values()))
        overlaps = {}
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            shared = sorted(input_keys[a].keys() & input_keys[b].keys())
            overlaps[a + '__' + b] = {'shared_query_count': len(shared), 'queries': [
                {'query_id': ident, a + '_diseases': sorted(input_keys[a][ident]), b + '_diseases': sorted(input_keys[b][ident])} for ident in shared]}
        write_json(fold_output / 'cross-split-profile-overlap.json', overlaps)
        aliases = {}
        if args.equivalent_copy_root:
            duplicate = Path(args.equivalent_copy_root) / folder.name
            for name in ('training.tsv', 'validation.tsv', 'test.tsv', 'profiles.json'):
                other = duplicate / name
                aliases[str(other.resolve())] = {'exists': other.exists(), 'byte_identical': other.exists() and sha(other) == sha(folder / name)}
        report[folder.name] = {'status': 'existing_splits_preserved',
            'source_rows': rows_by_split, 'clinical_cases': {s: len(v) for s, v in cases.items()},
            'unique_profile_inputs': {s: len(v) for s, v in input_keys.items()}, 'train_grouped_profile_gene_pairs': sum(len(g['train_answers']) for g in train_groups.values()),
            'cross_split_profile_overlaps': {name: v['shared_query_count'] for name, v in overlaps.items()},
            'source_case_row_integrity': all(sum(len(c['source_rows']) for c in cases[s]) == rows_by_split[s] for s in paths),
            'heldout_disease_in_training_cases': 0, 'heldout_disease_in_shared_ontology_queries_answers': 0,
            'duplicate_source_copies': aliases, 'labels': 'per-case answers unchanged; TRAIN-only grouped unions auxiliary; no cross-split union labels'}
    write_json(output / 'inventory.json', {'status': 'IRI_bank_ready', 'folds': report,
        'missing_requested_fold_numbers': sorted(set(range(10)) - {int(p.name[4:]) for p in folds}),
        'common_ontology_group_count': json.loads((common / 'inventory.json').read_text())['full_group_count'],
        'shared_ontology_train_queries': len(common_selected), 'ontology_split': 'none; all selected ontology queries are shared TRAIN background',
        'clinical_pattern': 'P(associated_with,I(P(has_symptom,HP_i)...))',
        'clinical_semantics': 'one shared existential disease; direct AST role names and preimage convention',
        'clinical_query_keys': 'Scala-compatible serialization of constructed clinical AST, not a claim of asserted OWL axiom provenance',
        'label_source': 'original fold TSV rows; no labels inferred by ontology projector', 'inputs': inputs,
        'coverage_status': 'IRI bank only; numeric adapter pending; no missing vocabulary silently removed',
        'source_sha256': sha(__file__), 'elapsed_seconds_before_hashing': time.monotonic() - started})
    for path, expected in inputs.items():
        assert sha(path) == expected
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*')) if path.is_file()}
    write_json(output / 'COMPLETE.json', {'status': 'IRI_bank_ready_existing_folds_preserved', 'files': files,
        'source_sha256': sha(__file__), 'common_projection_complete_sha256': sha(common / 'COMPLETE.json'),
        'common_shared_projection': str(common.resolve()), 'elapsed_seconds': time.monotonic() - started})
    print(json.dumps({'folds': len(folds), 'shared_ontology_train_queries': len(common_selected),
        'clinical_counts': {f: {'rows': v.get('source_rows'), 'cases': v.get('clinical_cases')} for f, v in report.items()},
        'elapsed_seconds': time.monotonic() - started}), flush=True)


if __name__ == '__main__':
    main()
