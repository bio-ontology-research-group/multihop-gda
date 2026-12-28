"""Prepare score-free patient candidates from existing immutable clinical validation snapshots."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import re

from prepare import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze = read(args.freeze)
    members = freeze['val_membership']
    assert len(members) == 447
    vocabulary = read(args.packet / 'graph/vocabulary.json')['entities']
    bank = read(args.packet / 'bank-native1931-proposal/bank.json')
    graph_genes = sorted(value for name, value in vocabulary.items() if re.fullmatch(r'http://mowl\.borg/[0-9]+', name))
    assert len(graph_genes) == 22834
    sources = {}
    def source(role):
        record = freeze['inputs'][role]
        path = Path(record['archive'])
        assert sha(path) == record['sha256'], role
        sources[role] = {'path': str(path), 'sha256': record['sha256']}
        return path
    truth = {}
    with source('truth').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['case_id'] in members:
                assert row['case_id'] not in truth
                truth[row['case_id']] = [(row.get('chrom_fixed') or '').replace('chr', ''), str(int(float(row['pos']))), row['ref'], row['alt']]
    assert set(truth) == set(members)
    candidate_roles = {role.rsplit(':variants:', 1)[1]: role for role in freeze['inputs'] if ':variants:' in role}
    assert set(candidate_roles) == set(members)
    cases, counts = {}, Counter()
    for case in sorted(members):
        variants = {}
        with source(candidate_roles[case]).open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                key = (row['CONTIG'].replace('chr', ''), row['START'], row['REF'], row['ALT'])
                assert all(key)
                variant = variants.setdefault(key, {'gene_ids': set(), 'entrez': set()})
                gene = row['ENTREZ_GENE_ID']
                if gene:
                    variant['entrez'].add(gene)
                    iri = 'http://mowl.borg/' + gene
                    if iri in vocabulary:
                        variant['gene_ids'].add(vocabulary[iri])
        assert variants
        counts['variants'] += len(variants)
        counts['unrepresented_gene_variants'] += sum(not row['gene_ids'] for row in variants.values())
        counts['absent_causal_variants'] += tuple(truth[case]) not in variants
        cases['http://mowl.borg/' + case.replace(':', '_')] = {'case_id': 'http://mowl.borg/' + case.replace(':', '_'), 'native_case_id': case, 'stratum': members[case], 'causal_key': truth[case], 'variants': [{'key': list(key), 'gene_ids': sorted(row['gene_ids']), 'entrez': sorted(row['entrez'])} for key, row in sorted(variants.items())]}
    rows = [cases[row['case_id']] for row in bank['validation']]
    domain = sorted({gene for row in rows for variant in row['variants'] for gene in variant['gene_ids']})
    assert set(domain) <= set(graph_genes)
    write(args.output / 'patient-validation.json', rows)
    write(args.output / 'score-gene-domain.json', domain)
    write(args.output / 'COMPLETE.json', {'status': 'PROVISIONAL_EXISTING_EXPORT_MEMBERSHIP_NOT_ACCEPTED', 'files': {name: sha(args.output / name) for name in ('patient-validation.json', 'score-gene-domain.json')}, 'source_freeze_sha256': sha(args.freeze), 'source_inputs': sources, 'patient_counts': dict(Counter(members.values())), 'candidate_counts': dict(counts), 'clinical_ranking_unit': 'variant', 'score_domain_genes': len(domain), 'graph_genes': len(graph_genes), 'domain_semantics': 'represented VALpatient candidate gene union for scorecolumns and per-geneLOO; each patient ranks ownvariants, no fixed gene rankingpool', 'source_scores_read': False, 'test_read': False, 'cadd_used': False, 'native_policy': 'unique coordinates; max phenotype score over assigned represented genes; median over scoreable variant scores for missing MS; minmax per case; native absent causal variant rank=(own variant count+1)/2'})
    print(json.dumps({'output': str(args.output), 'patients': len(rows), 'counts': dict(counts)}))


if __name__ == '__main__':
    main()
