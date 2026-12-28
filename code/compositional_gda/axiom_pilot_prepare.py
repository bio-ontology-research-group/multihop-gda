"""Freeze source-matched complex ontology queries and licensed one-hop controls."""
import argparse
from pathlib import Path

import numpy as np

from compositional_gda.common import atomic_savez, read_json, sha, write_json
from compositional_gda.data import PreparedData
from compositional_gda.axiom_queries import AxiomQueryBank, canonical, key
from compositional_gda.axiom_model import numeric


def prepare(timing_snapshot, output):
    snapshot, output = Path(timing_snapshot), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest = read_json(snapshot / 'manifest.json')
    for name, digest in manifest['files'].items():
        if sha(snapshot / name) != digest:
            raise ValueError('Reviewed timing snapshot changed')
    previous = read_json(snapshot / 'bank/bank.json')
    extraction = Path(previous['source_extraction'])
    if sha(extraction / 'COMPLETE.json') != previous['source_extraction_complete_sha256']:
        raise ValueError('Source extraction identity differs')
    complete = read_json(extraction / 'COMPLETE.json')
    if sha(extraction / 'axioms.json') != complete['files']['axioms.json']:
        raise ValueError('Full collected axiom input changed')
    facts = read_json(extraction / 'axioms.json')
    selected = [canonical(row['provenance'][0]['query']) for row in previous['ontology_queries']
                if row['pattern'] in ('P(I(Anchor,P(Anchor)))', 'P(I(Anchor,P(Anchor),P(Anchor)))')]
    if len(selected) != 16:
        raise ValueError('Expected eight pip and eight ppip source queries')
    controls = []
    for query in selected:
        anchors = [child for child in query[2][1] if child[0] == 'a']
        if query[0] != 'p' or query[2][0] != 'i' or len(anchors) != 1:
            raise ValueError('No unique named conjunct for licensed control')
        controls.append(('p', query[1], anchors[0]))
    bank = AxiomQueryBank(facts['records'], facts['classes'], facts['subclass_edges'], facts['equivalences'],
                         selected_keys=selected, extra_filter_keys=controls)
    entities, relations = previous['entities'], previous['relations']
    class_ids = np.asarray(previous['class_ids'], dtype=np.int64)
    rows, pools = [], {}
    for index, (query, control) in enumerate(zip(selected, controls)):
        real, simple = bank.entry(query), bank.entry(control)
        positives = real['asserted_answers']
        if not set(positives) <= set(simple['licensed_mask']):
            raise ValueError('Control lacks a proof for the matched source target')
        shared = sorted(set(real['licensed_mask']) | set(simple['licensed_mask']))
        shared_ids = sorted(entities[name] for name in shared)
        pool = class_ids[~np.isin(class_ids, shared_ids)]
        if len(pool) < 32:
            raise ValueError('Insufficient eligible shared unknown classes')
        pools[f'pair_{index:02d}'] = pool
        rows.append({'index': index, 'pattern': real['pattern'], 'source_query': query, 'control_query': control,
                     'complex_numeric_ast': numeric(query, entities, relations),
                     'control_numeric_ast': numeric(control, entities, relations),
                     'positive_ids': [entities[name] for name in positives],
                     'positive_names': positives, 'source_cardinality_weight': float(np.sqrt(1 / (4 + len(positives)))),
                     'complex_asserted_ids': [entities[name] for name in real['asserted_answers']],
                     'complex_licensed_ids': [entities[name] for name in real['licensed_mask']],
                     'control_asserted_ids': [entities[name] for name in simple['asserted_answers']],
                     'control_licensed_ids': [entities[name] for name in simple['licensed_mask']],
                     'shared_training_licensed_ids': shared_ids, 'eligible_unknown_count': len(pool),
                     'source_provenance': real['provenance'],
                     'control_proof': {'rule': 'same outer existential plus conjunction elimination',
                                       'source_query_key': key(query), 'named_conjunct': control[2][1],
                                       'positive_policy': 'licensed consequence of the exact collected source axiom, not a standalone asserted label'},
                     'complex_rule_answers': real['licensed_rule_answers'], 'control_rule_answers': simple['licensed_rule_answers']})
    rng = np.random.default_rng(119)
    permutation = list(range(len(rows)))
    for pattern in sorted({row['pattern'] for row in rows}):
        positions = [i for i, row in enumerate(rows) if row['pattern'] == pattern]
        for attempt in range(10000):
            candidate = rng.permutation(positions).tolist()
            if all(left != right for left, right in zip(positions, candidate)):
                for left, right in zip(positions, candidate):
                    permutation[left] = right
                break
        else:
            raise ValueError('No fixed within-pattern derangement')
    data = PreparedData(previous['prepared_data'])
    if data.identity_sha256 != previous['prepared_identity_sha256']:
        raise ValueError('Prepared fold changed')
    diseases, panel_rows = data.validation_panel(32)
    clinical = {'diseases': diseases, 'rows': panel_rows,
                'profiles': [[entities[p] for p in sorted(set(data.profiles[d]))] for d in diseases],
                'answers': [[entities[g] for g, source_disease in panel_rows if source_disease == d] for d in diseases],
                'forward_relations': [data.relations['associated_with'], data.relations['has_symptom']],
                'inverse_relations': [data.relations['inverse:has_symptom'], data.relations['inverse:associated_with']],
                'scope': 'Fixed existing32-validation BMA readouts, exploratory only; no model selection or outer test'}
    payload = {name: previous[name] for name in ('entities', 'relations', 'num_entities', 'num_relations',
                'class_names', 'class_ids', 'gene_ids', 'base_queries', 'original_graph_entity_count',
                'base_negative_policy', 'prepared_data', 'prepared_identity_sha256', 'prepared_files')}
    payload.update(format='source-paired-ontology-pilot-v1', pairs=rows, swapped_source_indices=permutation,
                   validation_bma=clinical, source_extraction_complete_sha256=sha(extraction / 'COMPLETE.json'),
                   source_extraction=str(extraction.resolve()), timing_manifest_sha256=sha(snapshot / 'manifest.json'),
                   positive_policy='Same collected source A draw in both arms; control explicitly licensed via conjunction elimination',
                   negative_policy='Uniform with replacement from shared union-mask complement; evaluation uses each query own licensed set',
                   auxiliary_weight_policy='same source asserted cardinality in both arms, fixed group fractions .75/.25',
                   endpoint={'updates': 6000, 'fit_every': 1000, 'selection': 'none', 'maximum_campaign_wall_seconds': 600},
                   source_hashes={name: sha(Path(__file__).with_name(name)) for name in
                                  ('axiom_pilot_prepare.py', 'axiom_queries.py', 'axiom_model.py', 'models.py', 'data.py')})
    output.mkdir(parents=True)
    atomic_savez(output / 'negative-pools.npz', **pools)
    write_json(output / 'bank.json', payload)
    write_json(output / 'COMPLETE.json', {'files': {name: sha(output / name) for name in ('bank.json', 'negative-pools.npz')},
               'source_hashes': payload['source_hashes'], 'timing_manifest_sha256': payload['timing_manifest_sha256']})
    print({'pairs': len(rows), 'unique_controls': len(set(controls)),
           'source_targets': sum(len(row['positive_ids']) for row in rows),
           'eligible_unknown_minimum': min(row['eligible_unknown_count'] for row in rows)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--timing-snapshot', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.timing_snapshot, args.output)
