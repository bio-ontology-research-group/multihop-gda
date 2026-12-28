"""Freeze all empirical TRAIN profile groups and full validation without heldout label merging."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.data import PreparedData
from compositional_gda.profile_pool_core import load_bank


def prepare(probe, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    bank, _ = load_bank(probe)
    data = PreparedData(bank['prepared_data'])
    patients = defaultdict(set)
    for gene, disease in data.rows['training']:
        patients[disease].add(gene)
    groups, singleton = {}, defaultdict(set)
    for disease, genes in patients.items():
        profile = tuple(sorted(set(data.profiles[disease])))
        if not profile or disease not in data.entities or any(hp not in data.entities or '/HP_' not in hp for hp in profile):
            raise ValueError('TRAIN profile outside clean vocabulary')
        row = groups.setdefault(profile, {'diseases': set(), 'genes': set()})
        row['diseases'].add(disease)
        row['genes'].update(genes)
        for hp in profile:
            singleton[hp].update(genes)
    records = []
    for profile, row in sorted(groups.items()):
        genes, diseases = sorted(row['genes']), sorted(row['diseases'])
        records.append({'index': len(records), 'source_patient': diseases[0],
                        'profile': [data.entities[h] for h in profile], 'phenotype_names': list(profile),
                        'signature_sha256': canonical_sha(profile), 'positive_names': genes,
                        'positive_ids': [data.entities[g] for g in genes],
                        'patient_positive_ids': [data.entities[g] for g in genes],
                        'known_disease_names': diseases, 'known_disease_ids': [data.entities[d] for d in diseases],
                        'source_cardinality_weight': float(np.sqrt(1 / (4 + len(genes))))})
    if len(records) != 4804 or len(patients) != 4908 or sum(len(r['positive_ids']) for r in records) != 5353:
        raise ValueError('Reviewed full TRAIN group inventory differs')
    entities = data.entities
    pools, known = {}, {}
    for hp, genes in sorted(singleton.items()):
        hp_id = entities[hp]
        known[str(hp_id)] = sorted(entities[g] for g in genes)
        rejected = set(known[str(hp_id)])
        values = np.asarray([g for g in bank['gene_ids'] if g not in rejected], dtype=np.int32)
        if len(values) < 32:
            raise ValueError('Insufficient conservative negatives')
        pools['hp_' + str(hp_id)] = values
    validation, rows = data.validation_panel(545)
    if len(validation) != 545 or len(rows) != 586:
        raise ValueError('Full validation cohort differs')
    full_validation = {'diseases': validation, 'rows': rows,
                       'profiles': [[entities[h] for h in sorted(set(data.profiles[d]))] for d in validation],
                       'answers': [[entities[g] for g, d in rows if d == disease] for disease in validation]}
    rng = np.random.default_rng(119)
    order = rng.permutation(545)
    swaps = np.empty(545, dtype=np.int64)
    swaps[order] = np.roll(order, 1)
    bank.update({'format': 'all-TRAIN-empirical-profile-bank-v1', 'profiles': records,
                 'probe_profiles': bank['profiles'], 'probe_swap_indices': bank['swap_indices'],
                 'validation': full_validation, 'validation_swap_indices': swaps.tolist(),
                 'singleton_known_genes': known, 'all_TRAIN_group_count': len(records),
                 'all_TRAIN_disease_count': len(patients), 'source_sha256': sha(__file__),
                 'probe_bank': str(Path(probe).absolute()), 'probe_complete_sha256': sha(Path(probe) / 'COMPLETE.json'),
                 'source_mixture': 'uniform canonical4804 groups with replacement,32aux plus96common1p',
                 'budget': '50000 updates; scheduled fits0/every2000/final; one bounded allocation per arm'})
    output.mkdir(parents=True)
    write_json(output / 'bank.json', bank)
    atomic_savez(output / 'negative-pools.npz', **pools)
    write_json(output / 'COMPLETE.json', {'source_sha256': sha(__file__),
               'parent_identity_sha256': data.identity_sha256,
               'files': {p.name: sha(p) for p in output.iterdir() if p.is_file()},
               'profile_queries': 4804, 'known_query_gene_pairs': 5353,
               'validation_patients': 545, 'validation_associations': 586})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.probe, args.output)
