"""Exact training-only conjunction answers for the isolated intersection pilot."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compositional_gda.common import canonical_sha, sha, write_json
from compositional_gda.data import PreparedData


class ConjunctionIndex:
    """Keep common-witness and separate-witness answer sets explicitly distinct."""

    def __init__(self, data):
        self.data = data
        self.gene_pool = set(data.entities[g] for g in data.candidates)
        self.training_diseases = set(d for _, d in data.rows['training'])
        heldout = set(d for split in ('validation', 'test') for _, d in data.rows[split])
        if self.training_diseases & heldout:
            raise ValueError('Training and held-out disease sets overlap')
        self.disease_genes = defaultdict(set)
        self.phenotype_diseases = defaultdict(set)
        for gene, disease in data.rows['training']:
            gid, did = data.entities[gene], data.entities[disease]
            if gid in self.gene_pool:
                self.disease_genes[did].add(gid)
        expected_symptoms = set()
        for disease in sorted(self.training_diseases):
            did = data.entities[disease]
            for phenotype in sorted(set(data.profiles[disease])):
                pid = data.entities[phenotype]
                self.phenotype_diseases[pid].add(did)
                expected_symptoms.add((did, pid))
        associated = data.relations['associated_with']
        symptoms = data.relations['has_symptom']
        actual_associations = set((int(h), int(t)) for h, r, t in data.triples if r == associated)
        expected_associations = set((data.entities[g], data.entities[d]) for g, d in data.rows['training'])
        actual_symptoms = set((int(h), int(t)) for h, r, t in data.triples if r == symptoms)
        if actual_associations != expected_associations or actual_symptoms != expected_symptoms:
            raise ValueError('Graph edges differ from training-only GDA/profile join')
        for relation, pairs in (('inverse:associated_with', expected_associations), ('inverse:has_symptom', expected_symptoms)):
            actual = set((int(t), int(h)) for h, r, t in data.triples if r == data.relations[relation])
            if actual != pairs:
                raise ValueError('Inverse graph relation is not the exact training transpose')
        self.phenotype_genes = {p: set().union(*(self.disease_genes[d] for d in diseases))
                                for p, diseases in self.phenotype_diseases.items()}
        self.disease_pool = set(data.entities[d] for d in self.training_diseases)
        self.audit = {'training_diseases': len(self.training_diseases),
                      'training_profile_phenotypes': len(self.phenotype_diseases),
                      'candidate_genes': len(self.gene_pool),
                      'linked_candidate_genes': len(set().union(*self.disease_genes.values())),
                      'graph_associations_exact': True, 'graph_training_symptoms_exact': True,
                      'heldout_profile_rows_used': 0}

    def query(self, anchors):
        anchors = tuple(sorted(set(int(p) for p in anchors)))
        if len(anchors) < 2 or any(p not in self.phenotype_diseases for p in anchors):
            raise ValueError('Conjunction needs at least two distinct training phenotypes')
        diseases = [self.phenotype_diseases[p] for p in anchors]
        genes = [self.phenotype_genes[p] for p in anchors]
        common_diseases = set.intersection(*diseases)
        gene_answers = set.intersection(*genes)
        shared_answers = set().union(*(self.disease_genes[d] for d in common_diseases))
        if not shared_answers <= gene_answers:
            raise ValueError('Shared-witness answers are not a subset of separate-witness answers')
        union_genes = set.union(*genes)
        union_diseases = set.union(*diseases)
        return {'anchors': list(anchors), 'answer_type': 'gene',
                'branch_gene_answers': [sorted(x) for x in genes],
                'branch_disease_answers': [sorted(x) for x in diseases],
                'gene_answers': sorted(gene_answers), 'shared_answers': sorted(shared_answers),
                'common_diseases': sorted(common_diseases),
                'gene_hard_pool': sorted(union_genes - gene_answers),
                'shared_hard_pool': sorted(union_genes - shared_answers),
                'different_witness_hard_pool': sorted(gene_answers - shared_answers),
                'disease_hard_pool': sorted(union_diseases - common_diseases),
                'branch_hard_pools': [sorted(union_genes - x) for x in genes],
                'strict_subset': shared_answers < gene_answers}


def prepare_bank(data, inventory, contrasts, output, count=128, seed=117):
    """Select a balanced, replayable pair bank without consulting held-out profiles."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    index = ConjunctionIndex(data)
    partitions = {False: [], True: []}
    seen = set()
    for line in Path(inventory).read_text().splitlines():
        row = json.loads(line)
        if row['k'] != 2:
            continue
        anchors = tuple(sorted(data.entities[p] for p in row['phenotypes']))
        if anchors in seen:
            raise ValueError('Duplicate canonical inventory pair')
        seen.add(anchors)
        record = index.query(anchors)
        if not record['shared_answers'] or not record['gene_answers']:
            raise ValueError('Positive bank inventory unexpectedly contains no-answer pair')
        partitions[record['strict_subset']].append(record)
    if count % 2:
        raise ValueError('Balanced pair-bank size must be even')
    rng = random.Random(seed)
    selected = []
    for strict in (False, True):
        pool = sorted(partitions[strict], key=lambda row: row['anchors'])
        selected.extend(rng.sample(pool, count // 2))
    selected.sort(key=lambda row: row['anchors'])
    contrast_rows = []
    for line in Path(contrasts).read_text().splitlines():
        row = json.loads(line)
        if row['k'] != 2:
            continue
        record = index.query([data.entities[p] for p in row['phenotypes']])
        if record['gene_answers'] and not record['shared_answers']:
            contrast_rows.append(record)
    payload = {'format': 'geometre-intersection-bank-v1', 'seed': seed,
               'selection': 'sorted inventory pair strata; random.Random(seed).sample equal then strict; canonical final sort',
               'prepared_identity_sha256': data.identity_sha256,
               'prepared_files': data.file_digests, 'source_sha256': sha(__file__),
               'inventory_sha256': sha(inventory), 'contrasts_sha256': sha(contrasts),
               'audit': index.audit, 'query_count': len(selected),
               'strict_subset_count': sum(row['strict_subset'] for row in selected),
               'gene_pool': sorted(index.gene_pool), 'disease_pool': sorted(index.disease_pool),
               'queries': selected, 'evaluation_only_no_shared_answer_contrasts': contrast_rows}
    payload['identity_sha256'] = canonical_sha(payload)
    write_json(output, payload)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--inventory', required=True)
    parser.add_argument('--contrasts', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    payload = prepare_bank(PreparedData(args.data), args.inventory, args.contrasts, args.output)
    print(json.dumps({'output': args.output, 'identity_sha256': payload['identity_sha256'],
                      'queries': payload['query_count'], 'audit': payload['audit']}))


if __name__ == '__main__':
    main()
