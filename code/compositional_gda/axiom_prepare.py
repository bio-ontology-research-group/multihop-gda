"""Prepare a bounded frozen ontology bank and paired graph-query timing inputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from compositional_gda.common import read_json, sha, write_json
from compositional_gda.data import PreparedData, QueryIndex
from compositional_gda.axiom_queries import AxiomQueryBank, SEMANTICS, canonical, key, role_identity, shape, subtrees
from compositional_gda.axiom_model import numeric

PATTERNS = ('Anchor', 'P(Anchor)', 'P(P(Anchor))', 'I(Anchor,P(Anchor))',
            'I(Anchor,P(Anchor),P(Anchor))', 'P(I(Anchor,P(Anchor)))',
            'P(I(Anchor,P(Anchor),P(Anchor)))')


def prepare(extraction, prepared, output, per_pattern=8):
    output, extraction = Path(output), Path(extraction)
    if output.exists():
        raise FileExistsError(output)
    complete = read_json(extraction / 'COMPLETE.json')
    if sha(extraction / 'axioms.json') != complete['files']['axioms.json']:
        raise ValueError('Extracted axioms changed')
    facts = read_json(extraction / 'axioms.json')
    for source in facts['inputs']:
        if sha(source['path']) != source['sha256']:
            raise ValueError('Ontology source changed')
    grouped = defaultdict(set)
    for record in facts['records']:
        node = canonical(record['query'])
        grouped[shape(node)].add(node)
    rng = np.random.default_rng(117)
    selected = []
    for pattern in PATTERNS:
        choices = sorted(grouped[pattern], key=key)
        if choices:
            selected.extend(choices[int(i)] for i in rng.permutation(len(choices))[:per_pattern])
    bank = AxiomQueryBank(facts['records'], facts['classes'], facts['subclass_edges'], facts['equivalences'], selected)
    data = PreparedData(prepared)
    entities = dict(data.entities)
    for name in sorted(bank.classes - entities.keys()):
        entities[name] = len(entities)
    heldout = {d for split in ('validation', 'test') for _, d in data.rows[split]}
    if heldout & entities.keys():
        raise ValueError('Ontology vocabulary reintroduced a heldout disease ID')
    relations = dict(data.relations)
    roles = sorted({child[1] for node in bank.asserted for child in subtrees(node) if child[0] == 'p'})
    for role in roles:
        symbol = role_identity(role)
        if symbol in relations:
            raise ValueError('Ontology-preimage symbol collides with graph relation vocabulary')
        relations[symbol] = len(relations)
    ontology = []
    excluded = []
    for node in bank.queries:
        entry = bank.entry(node)
        if not entry['eligible_unknown_count']:
            excluded.append({'query': node, 'reason': 'no eligible unknown class contrasts'})
            continue
        entry.update(numeric_ast=numeric(node, entities, relations),
                     asserted_ids=[entities[name] for name in entry['asserted_answers']],
                     licensed_ids=[entities[name] for name in entry['licensed_mask']],
                     licensed_rule_ids={rule: [entities[name] for name in values]
                                        for rule, values in entry['licensed_rule_answers'].items()})
        ontology.append(entry)
    if not any(row['pattern'] == 'P(Anchor)' for row in ontology):
        raise ValueError('No legitimate asserted one-projection controls exist')
    if not any(row['pattern'] not in ('Anchor', 'P(Anchor)') for row in ontology):
        raise ValueError('No complex timing queries exist')
    index = QueryIndex(data.triples, data.num_entities)
    base = []
    for row in np.random.default_rng(118).permutation(len(index))[:256]:
        relation = int(index.relations[row])
        base.append({'anchor': int(index.heads[row]), 'relation': relation,
                     'answers': index.answer_set(row).tolist(), 'weight': float(index.weights[row]),
                     'negative_pool': 'gene' if relation == data.relations['inverse:associated_with'] else 'all'})
    payload = {'format': 'axiom-query-pilot-bank-v1', 'semantics': SEMANTICS,
               'source_extraction_complete_sha256': sha(extraction / 'COMPLETE.json'),
               'source_extraction': str(extraction.resolve()), 'prepared_data': str(Path(prepared).resolve()),
               'prepared_identity_sha256': data.identity_sha256, 'prepared_files': data.file_digests,
               'entities': entities, 'relations': relations, 'num_entities': len(entities),
               'num_relations': len(relations), 'original_graph_entity_count': data.num_entities,
               'base_negative_policy': 'original prepared entity pool; gene-only for inverse associated_with',
               'class_names': sorted(bank.classes),
               'class_ids': [entities[name] for name in sorted(bank.classes)],
               'gene_ids': [entities[name] for name in data.candidates],
               'base_queries': base, 'ontology_queries': ontology, 'excluded_queries': excluded,
               'selection': {'seed': 117, 'base_seed': 118, 'per_pattern': per_pattern,
                             'allowed_patterns': PATTERNS, 'available_counts': {p: len(grouped[p]) for p in PATTERNS},
                             'selected_counts': dict(Counter(row['pattern'] for row in ontology))},
               'mask_iterations': bank.iterations, 'hierarchy_edges': facts['subclass_edges'],
               'named_equivalences': facts['equivalences'],
               'role_policy': 'distinct ontology-preimage rows in both arms; no default forward-role lookup',
               'source_hashes': {name: sha(Path(__file__).with_name(name)) for name in
                                  ('axiom_prepare.py', 'axiom_queries.py', 'axiom_model.py', 'models.py', 'data.py')}}
    output.mkdir(parents=True)
    write_json(output / 'bank.json', payload)
    write_json(output / 'COMPLETE.json', {'files': {'bank.json': sha(output / 'bank.json')},
               'source_extraction_complete_sha256': payload['source_extraction_complete_sha256'],
               'prepared_identity_sha256': data.identity_sha256, 'source_hashes': payload['source_hashes']})
    print({'queries': len(ontology), 'patterns': payload['selection']['selected_counts'],
           'classes': len(bank.classes), 'entities': len(entities), 'mask_iterations': bank.iterations}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--extraction', required=True)
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--per-pattern', type=int, default=8)
    args = parser.parse_args()
    prepare(args.extraction, args.prepared, args.output, args.per_pattern)
