"""Freeze exact TRAIN join truth and paired direct/composed graph-query banks."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from compositional_gda.common import atomic_savez, read_json, sha, write_json
from compositional_gda.data import PreparedData, QueryIndex, PathQueryIndex, verify_two_hop

HP_PREFIX = 'http://purl.obolibrary.org/obo/HP_'
DIRECT = ('causes_phenotype', 'inverse:causes_phenotype')


def prepare(prepared, panel_path, base_bank, output, panel_sha256):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    data = PreparedData(prepared)
    if sha(panel_path) != panel_sha256:
        raise ValueError('Reviewed archived TRAIN panel differs')
    panel = read_json(panel_path)
    base_complete = read_json(Path(base_bank) / 'COMPLETE.json')
    if sha(Path(base_bank) / 'bank.json') != base_complete['files']['bank.json']:
        raise ValueError('Common base bank artifact differs')
    base = read_json(Path(base_bank) / 'bank.json')
    if base['prepared_identity_sha256'] != data.identity_sha256:
        raise ValueError('Common base bank parent differs')
    original_entities = {name: index for name, index in base['entities'].items() if index < data.num_entities}
    if original_entities != data.entities:
        raise ValueError('Common base entity IDs differ')
    index = QueryIndex(data.triples, data.num_entities)
    forward = PathQueryIndex(index, data.relation_ids('forward'))
    inverse = PathQueryIndex(index, data.relation_ids('inverse'))
    path_proof = verify_two_hop(data, index, forward, inverse)
    entities, relations = dict(data.entities), dict(data.relations)
    for name in DIRECT:
        if name in relations:
            raise ValueError('Parent contains materialization role')
        relations[name] = len(relations)
    train_genes = defaultdict(set)
    for gene, disease in data.rows['training']:
        train_genes[disease].add(gene)
    joined = {(entities[gene], entities[hp]) for disease, genes in train_genes.items()
              for gene in genes for hp in set(data.profiles[disease])}
    forward_truth, inverse_truth = defaultdict(set), defaultdict(set)
    for gene, hp in joined:
        forward_truth[gene].add(hp)
        inverse_truth[hp].add(gene)
    for paths, truth in ((forward, forward_truth), (inverse, inverse_truth)):
        actual = {int(head): set(paths.answer_set(i).tolist()) for i, head in enumerate(paths.heads)}
        if actual != dict(truth):
            raise ValueError('Composed truth differs from independent TRAIN join')
    hp_ids = sorted(value for name, value in entities.items() if name.startswith(HP_PREFIX))
    gene_ids = [entities[name] for name in data.candidates]
    chosen_hp, selected, rng = set(), [], np.random.default_rng(117)
    for disease in panel['diseases']:
        if disease not in train_genes or sorted(train_genes[disease]) != panel['answers'][disease]:
            raise ValueError('Archived TRAIN panel answer set differs')
        profile = sorted(set(data.profiles[disease]))
        if profile != sorted(set(panel['phenotype_names'][disease])):
            raise ValueError('Archived TRAIN panel profile differs')
        for attempts in range(10000):
            hp = profile[int(rng.integers(len(profile)))]
            if hp not in chosen_hp:
                chosen_hp.add(hp)
                break
        else:
            raise ValueError('Unique phenotype-anchor selection infeasible')
        selected.append({'disease': disease, 'gene': sorted(train_genes[disease])[0], 'hp': hp,
                         'hp_rejected_draws': attempts})
    pairs, pools = [], {}
    for direction, truth, candidates in (('forward', forward_truth, hp_ids), ('inverse', inverse_truth, gene_ids)):
        for selected_row in selected:
            anchor = entities[selected_row['gene' if direction == 'forward' else 'hp']]
            answers = sorted(truth[anchor])
            i = len(pairs)
            eligible = np.asarray([value for value in candidates if value not in truth[anchor]], dtype=np.int64)
            if len(eligible) < 32:
                raise ValueError('Insufficient typed negatives')
            pools[f'pair_{i:02d}'] = eligible
            pairs.append({'index': i, 'direction': direction, 'anchor': anchor,
                          'positive_ids': answers, 'source_cardinality_weight': float(np.sqrt(1 / (4 + len(answers)))),
                          'path_relations': data.relation_ids(direction),
                          'direct_relations': [relations[DIRECT[0 if direction == 'forward' else 1]]],
                          'candidate_ids': candidates, 'source_selection': selected_row,
                          'eligible_negative_count': len(eligible)})
    materialized = np.asarray([(g, relations[DIRECT[0]], hp) for g, hp in sorted(joined)] +
                              [(hp, relations[DIRECT[1]], g) for g, hp in sorted(joined)], dtype=np.int64)
    direct_index = QueryIndex(materialized, data.num_entities)
    for row in pairs:
        found = np.flatnonzero((direct_index.heads == row['anchor']) & (direct_index.relations == row['direct_relations'][0]))
        if len(found) != 1 or direct_index.answer_set(int(found[0])).tolist() != row['positive_ids']:
            raise ValueError('Direct full-answer index differs')
    clinical = {}
    for split, diseases, rows in (
            ('train', panel['diseases'], [(g, d) for d in panel['diseases'] for g in sorted(train_genes[d])]),
            ('validation', *data.validation_panel(32))):
        clinical[split] = {'diseases': diseases, 'rows': rows,
                           'profiles': [[entities[hp] for hp in sorted(set(data.profiles[d]))] for d in diseases],
                           'answers': [[entities[g] for g, d in rows if d == disease] for disease in diseases],
                           'forward_relations': data.relation_ids('forward'), 'inverse_relations': data.relation_ids('inverse')}
    clinical['train']['swap_indices'] = panel['swap_indices']
    payload = {'format': 'TRAIN-materialization-paired-bank-v1', 'prepared_data': str(Path(prepared).absolute()),
               'prepared_identity_sha256': data.identity_sha256, 'prepared_files': data.file_digests,
               'panel_path': str(Path(panel_path).absolute()), 'panel_sha256': sha(panel_path),
               'base_bank': str(Path(base_bank).absolute()), 'base_complete_sha256': sha(Path(base_bank) / 'COMPLETE.json'),
               'entities': entities, 'relations': relations, 'num_entities': data.num_entities, 'num_relations': len(relations),
               'original_graph_entity_count': data.num_entities, 'base_queries': base['base_queries'],
               'gene_ids': gene_ids, 'hp_ids': hp_ids, 'TRAIN_join_HP_ids': sorted(inverse_truth),
               'pairs': pairs, 'clinical': clinical, 'join_pair_count': len(joined), 'path_proof': path_proof,
               'source_sha256': sha(__file__), 'negative_policy': 'all prepared-vocabulary HP entities forward; frozen candidates inverse; reject complete ALL-TRAIN join',
               'selection': 'fixed final; no selection; budget pending reviewed timing',
               'joint_contrast': 'direct versus composed relation parameterization and endpoint supervision, not adjacency-only'}
    output.mkdir(parents=True)
    write_json(output / 'bank.json', payload)
    atomic_savez(output / 'negative-pools.npz', **pools)
    atomic_savez(output / 'graph-unmaterialized.npz', triples=data.triples)
    atomic_savez(output / 'graph-materialized.npz', triples=np.concatenate([data.triples, materialized]))
    write_json(output / 'COMPLETE.json', {'source_sha256': sha(__file__), 'parent_identity_sha256': data.identity_sha256,
               'files': {p.name: sha(p) for p in output.iterdir() if p.is_file()},
               'join_pairs': len(joined), 'direct_inverse_edges': len(materialized)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--panel', required=True)
    parser.add_argument('--base-bank', required=True)
    parser.add_argument('--panel-sha256', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.prepared, args.panel, args.base_bank, args.output, args.panel_sha256)
