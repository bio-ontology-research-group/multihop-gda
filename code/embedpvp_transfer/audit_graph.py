"""Check the retained PFS graph against frozen split identities without scoring held-out cases."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from prepare import read, sha, write


def pairs(path):
    with path.open(newline='') as stream:
        return {(row['Gene'], row['Case']) for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedpvp-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.embedpvp_root.resolve()
    prepared = source / 'data/linkgda/prepared_owl2vecstar_fold0_v2'
    graph = source / 'data/clmpt/q0_pfe_20261116/graph'
    manifest = read(prepared / 'manifest.json')
    for name in ('fold_train', 'fold_val', 'fold_test'):
        assert sha(prepared / manifest['inputs'][name]['copy']) == manifest['inputs'][name]['sha256']
    assert sha(prepared / 'heldout_case_ids.txt') == manifest['outputs']['heldout_case_ids.txt']
    splits = {name: pairs(prepared / manifest['inputs']['fold_' + name]['copy']) for name in ('train', 'val', 'test')}
    cases = {name: {case for gene, case in rows} for name, rows in splits.items()}
    assert {name: len(rows) for name, rows in cases.items()} == {'train': 2450, 'val': 447, 'test': 920}
    assert not cases['train'] & (cases['val'] | cases['test']) and not cases['val'] & cases['test']
    heldout = set((prepared / 'heldout_case_ids.txt').read_text().splitlines())
    assert heldout == cases['val'] | cases['test']
    vocabulary = read(graph / 'vocabulary.json')
    entities = vocabulary['entities']
    assert not heldout & set(entities)
    triples = np.load(graph / 'triples.npy', mmap_mode='r')
    expected = {(entities[gene], entities[case]) for gene, case in splits['train']}
    role = vocabulary['relations']['http://mowl.borg/associated_with']
    actual = {(int(row[0]), int(row[2])) for row in triples[triples[:, 1] == role]}
    assert actual == expected
    roles = vocabulary['relations']
    assert not any('causes_phenotype' in name for name in roles)
    numeric_genes = {index for name, index in entities.items() if name.startswith('http://mowl.borg/') and 'PAVS_' not in name}
    numeric_hp = {index for name, index in entities.items() if name.startswith('http://purl.obolibrary.org/obo/HP_')}
    forward_hp = np.isin(triples[:, 0], list(numeric_genes)) & np.isin(triples[:, 2], list(numeric_hp))
    reverse_hp = np.isin(triples[:, 2], list(numeric_genes)) & np.isin(triples[:, 0], list(numeric_hp))
    assert not np.any(forward_hp | reverse_hp)
    assert sha(prepared / 'triples.tsv') == manifest['outputs']['triples.tsv']
    remaining = {tuple(map(int, row)) for row in triples[triples[:, 1] % 2 == 0]}
    original_count = len(remaining)
    removed_materialized = 0
    expected_forward = set()
    with (prepared / 'triples.tsv').open() as stream:
        for line in stream:
            head, relation, tail = line.rstrip('\n').split('\t')
            if relation == 'http://mowl.borg/causes_phenotype':
                removed_materialized += 1
                continue
            item = (entities[head], roles[relation], entities[tail])
            expected_forward.add(item)
    assert remaining == expected_forward, {'missing': len(expected_forward - remaining), 'extra': len(remaining - expected_forward)}
    assert removed_materialized == 26554
    native_mp_role = roles['http://mowl.borg/has_phenotype']
    native_mp_count = int(np.count_nonzero(triples[:, 1] == native_mp_role))
    train_genes = {gene for gene, case in splits['train']}
    novel = {gene for gene, case in splits['val'] | splits['test']} - train_genes
    assert not {entities[gene] for gene in novel if gene in entities} & {head for head, tail in actual}
    write(args.output, {'passed': True, 'split_sha256': {name: manifest['inputs']['fold_' + name]['sha256'] for name in splits}, 'heldout_ids_sha256': sha(prepared / 'heldout_case_ids.txt'), 'case_counts': {name: len(rows) for name, rows in cases.items()}, 'training_associations': len(actual), 'heldout_nodes': 0, 'novel_positive_association_exposures': 0, 'novel_gene_count': len(novel), 'materialized_relation_symbols': 0, 'gene_HP_shortcuts_both_directions': 0, 'prepared_forward_edges_exact_after_removing_materialized': original_count, 'removed_materialized_edges': removed_materialized, 'native_gene_MP_edges': native_mp_count, 'prepared_triples_sha256': sha(prepared / 'triples.tsv'), 'triples_sha256': sha(graph / 'triples.npy'), 'vocabulary_sha256': sha(graph / 'vocabulary.json'), 'scope': 'Fresh graph association exposure and node exclusion check. No held-out scores generated; ordinary gene annotation edges remain allowed.'})
    print(json.dumps({'passed': True, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
