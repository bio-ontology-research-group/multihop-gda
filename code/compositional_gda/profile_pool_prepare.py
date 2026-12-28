"""Prepare empirical identical-profile clinical labels and conservative singleton masks."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.data import PreparedData

HP_PREFIX = 'http://purl.obolibrary.org/obo/HP_'


def prepare(prepared, panel_path, panel_sha256, base_bank, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    data = PreparedData(prepared)
    if sha(panel_path) != panel_sha256:
        raise ValueError('Reviewed TRAIN panel differs')
    panel = read_json(panel_path)
    base_bank = Path(base_bank)
    base_complete = read_json(base_bank / 'COMPLETE.json')
    if sha(base_bank / 'bank.json') != base_complete['files']['bank.json']:
        raise ValueError('Common base artifact differs')
    base = read_json(base_bank / 'bank.json')
    if base['prepared_identity_sha256'] != data.identity_sha256:
        raise ValueError('Common base parent differs')
    if {name: index for name, index in base['entities'].items() if index < data.num_entities} != data.entities:
        raise ValueError('Common base entity identity differs')
    patient_genes = defaultdict(set)
    for gene, disease in data.rows['training']:
        patient_genes[disease].add(gene)
    candidate_set = set(data.candidates)
    group_diseases, group_genes, singleton_genes = defaultdict(set), defaultdict(set), defaultdict(set)
    for disease, genes in patient_genes.items():
        signature = tuple(sorted(set(data.profiles[disease])))
        if disease not in data.entities or not genes <= candidate_set or any(hp not in data.entities for hp in signature):
            raise ValueError('TRAIN group source outside verified entity/candidate vocabulary')
        if not signature or any(not hp.startswith(HP_PREFIX) for hp in signature):
            raise ValueError('TRAIN profiles must contain observed HP entities only')
        group_diseases[signature].add(disease)
        group_genes[signature].update(genes)
        for hp in signature:
            singleton_genes[hp].update(genes)
    groups = []
    for signature in sorted(group_diseases):
        groups.append({'signature': list(signature), 'diseases': sorted(group_diseases[signature]),
                       'genes': sorted(group_genes[signature])})
    entities = data.entities
    gene_ids = [entities[name] for name in data.candidates]
    candidate_set = set(data.candidates)
    profile_queries = []
    pools, singleton = {}, {}
    for i, disease in enumerate(panel['diseases']):
        if disease not in patient_genes or sorted(patient_genes[disease]) != panel['answers'][disease]:
            raise ValueError('Archived TRAIN patient labels differ')
        signature = tuple(sorted(set(data.profiles[disease])))
        if list(signature) != sorted(set(panel['phenotype_names'][disease])):
            raise ValueError('Archived TRAIN phenotype names differ')
        genes = group_genes[signature]
        if not genes <= candidate_set:
            raise ValueError('Merged clinical labels outside candidate set')
        profile_queries.append({'index': i, 'source_patient': disease,
                                'signature_sha256': canonical_sha(signature),
                                'profile': [entities[hp] for hp in signature], 'phenotype_names': list(signature),
                                'positive_ids': [entities[g] for g in sorted(genes)],
                                'positive_names': sorted(genes), 'known_disease_names': sorted(group_diseases[signature]),
                                'known_disease_ids': [entities[d] for d in sorted(group_diseases[signature])],
                                'patient_positive_ids': [entities[g] for g in sorted(patient_genes[disease])],
                                'source_cardinality_weight': float(np.sqrt(1 / (4 + len(genes))))})
        for hp in signature:
            if not genes <= singleton_genes[hp]:
                raise ValueError('Exact-profile labels not licensed by singleton TRAIN join')
            hp_id = entities[hp]
            if str(hp_id) in singleton:
                continue
            answers = sorted(entities[g] for g in singleton_genes[hp])
            singleton[str(hp_id)] = answers
            forbidden = set(answers)
            eligible = np.asarray([g for g in gene_ids if g not in forbidden], dtype=np.int64)
            if len(eligible) < 32:
                raise ValueError('Insufficient conservative singleton gene negatives')
            pools['hp_' + str(hp_id)] = eligible
    flattened = [gene for row in profile_queries for gene in row['positive_ids']]
    if len(flattened) != len(set(flattened)):
        raise ValueError('Small diagnostic canonical-profile gene sets overlap')
    if len({tuple(row['profile']) for row in profile_queries}) != len(profile_queries):
        raise ValueError('Small source-profile bank contains duplicate canonical inputs')
    validation, rows = data.validation_panel(32)
    clinical_validation = {'diseases': validation, 'rows': rows,
                           'profiles': [[entities[h] for h in sorted(set(data.profiles[d]))] for d in validation],
                           'answers': [[entities[g] for g, d in rows if d == disease] for disease in validation]}
    payload = {'format': 'empirical-clinical-profile-pool-bank-v1', 'prepared_data': str(Path(prepared).absolute()),
               'prepared_identity_sha256': data.identity_sha256, 'prepared_files': data.file_digests,
               'panel_path': str(Path(panel_path).absolute()), 'panel_sha256': panel_sha256,
               'base_bank': str(base_bank.absolute()), 'base_complete_sha256': sha(base_bank / 'COMPLETE.json'),
               'entities': data.entities, 'relations': data.relations, 'num_entities': data.num_entities,
               'num_relations': data.num_relations, 'original_graph_entity_count': data.num_entities,
               'gene_ids': gene_ids, 'hp_ids': sorted(value for name, value in data.entities.items() if name.startswith(HP_PREFIX)),
               'base_queries': base['base_queries'], 'profiles': profile_queries,
               'singleton_known_genes': singleton, 'validation': clinical_validation,
               'swap_indices': panel['swap_indices'], 'inverse_relations': data.relation_ids('inverse'),
               'forward_relations': data.relation_ids('forward'), 'all_TRAIN_group_count': len(groups),
               'all_TRAIN_disease_count': len(patient_genes),
               'truth': 'observed identical canonical TRAIN-profile GDA union, not graph superset or logical conjunction',
               'negative_policy': 'paired singleton full-TRAIN join union exact-profile labels; uniform replacement frozen candidate genes',
               'source_mixture': 'each of16 profiles twice per32auxbatch,96 common native1p',
               'source_sha256': sha(__file__), 'budget': 'not assigned before reviewed cost measurement'}
    output.mkdir(parents=True)
    write_json(output / 'bank.json', payload)
    write_json(output / 'all-TRAIN-profile-groups.json', groups)
    atomic_savez(output / 'negative-pools.npz', **pools)
    write_json(output / 'COMPLETE.json', {'source_sha256': sha(__file__), 'parent_identity_sha256': data.identity_sha256,
               'files': {p.name: sha(p) for p in output.iterdir() if p.is_file()},
               'profile_queries': len(profile_queries),
               'known_query_gene_pairs': sum(len(row['positive_ids']) for row in profile_queries),
               'patient_gene_pairs': sum(len(row['patient_positive_ids']) for row in profile_queries)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--panel', required=True)
    parser.add_argument('--panel-sha256', required=True)
    parser.add_argument('--base-bank', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.prepared, args.panel, args.panel_sha256, args.base_bank, args.output)
