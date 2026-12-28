"""Audit exported clinical labels and vocabulary against unchanged original fold files."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compositional_gda.common import sha, write_json


def main():
    """Verify saved artifacts and source rows without training or repartitioning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True)
    parser.add_argument('--fold-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    bank, source, output = map(Path, (args.bank, args.fold_root, args.output))
    if output.exists():
        raise FileExistsError(output)
    complete = json.loads((bank / 'COMPLETE.json').read_text())
    for name, digest in complete['files'].items():
        assert sha(bank / name) == digest
    inventory = json.loads((bank / 'inventory.json').read_text())
    reports = {}
    for name in inventory['folds']:
        folder = source / name
        vocab_path = folder / 'vocabulary.json'
        vocab = json.loads(vocab_path.read_text())
        available = set(vocab['entities'])
        profiles = json.loads((folder / 'profiles.json').read_text())
        missing, split_keys, total_rows = {}, {}, {}
        train_union = defaultdict(set)
        for split, file_name in [('train', 'training.tsv'), ('validation', 'validation.tsv'), ('test', 'test.tsv')]:
            path = folder / file_name
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream, delimiter='\t'))
            source_sha = sha(path)
            emitted = [json.loads(line) for line in (bank / name / (split + '-cases.jsonl')).open()]
            positions = []
            missing_hp, missing_genes = set(), set()
            split_keys[split] = {case['query_id'] for case in emitted}
            for case in emitted:
                disease = case['source_disease']
                assert case['split'] == split
                assert case['original_profile'] == profiles[disease]
                selected = [rows[record['row_index']] for record in case['source_rows']]
                assert all(row['Disease'] == disease for row in selected)
                assert sorted(set(row['Gene'] for row in selected)) == case['answers']
                assert [row['Gene'] for row in selected] == case['source_gene_occurrences']
                assert case['source_sha256'] == source_sha
                assert hashlib.sha256(case['canonical_key'].encode()).hexdigest() == case['query_id']
                for record in case['source_rows']:
                    index = record['row_index']
                    assert record['row_id'] == source_sha + ':' + str(index)
                    assert record['gene'] == rows[index]['Gene']
                    positions.append(index)
                query = case['query']
                assert query['op'] == 'P' and query['role'] == 'associated_with'
                child = query['child']
                branches = child['children'] if child['op'] == 'I' else [child]
                assert all(branch['op'] == 'P' and branch['role'] == 'has_symptom' and branch['child']['op'] == 'Anchor' for branch in branches)
                assert {branch['child']['iri'] for branch in branches} == set(profiles[disease])
                missing_hp.update(set(profiles[disease]) - available)
                missing_genes.update(set(case['answers']) - available)
                if split == 'train':
                    train_union[case['query_id']].update(case['answers'])
            assert sorted(positions) == list(range(len(rows)))
            total_rows[split] = len(rows)
            missing[split] = {'missing_hp': sorted(missing_hp), 'missing_genes': sorted(missing_genes)}
        groups = json.loads((bank / name / 'train-profile-groups.json').read_text())
        assert {group['query_id']: set(group['train_answers']) for group in groups} == dict(train_union)
        overlaps = json.loads((bank / name / 'cross-split-profile-overlap.json').read_text())
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            assert overlaps[a + '__' + b]['shared_query_count'] == len(split_keys[a] & split_keys[b])
        reports[name] = {'every_source_row_exactly_once': True, 'answers_unchanged': True,
            'shared_witness_AST_verified': True, 'train_grouped_unions_train_only': True,
            'source_rows': total_rows, 'clinical_missing_vocabulary': missing,
            'source_vocabulary_sha256': sha(vocab_path)}
    write_json(output, {'status': 'verified', 'bank_complete_sha256': sha(bank / 'COMPLETE.json'),
        'audit_source_sha256': sha(__file__), 'folds': reports, 'full_numeric_adapter': False,
        'scope': 'saved IRI clinical labels/AST/source coverage; no GPU or training; no ontology repartition'})
    print(json.dumps({'status': 'verified', 'folds': len(reports), 'missing_clinical_symbols': sum(len(p['missing_hp']) + len(p['missing_genes']) for f in reports.values() for p in f['clinical_missing_vocabulary'].values())}))


if __name__ == '__main__':
    main()
