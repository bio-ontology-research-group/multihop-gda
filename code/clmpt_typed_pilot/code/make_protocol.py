"""Write the frozen clmpt-typed-pilot protocol from the pinned suite production protocol and verified inputs.

The protocol pins: the four conditions; the frozen recipe of suite-query-v2 production (learning rate 1e-4,
weight decay 1e-4, temperature 0.1, full13 F13_sqrt mixture, 20,000 updates, validation every 500); the AND
inner temperature 1.0; the fold-0 bank record with its ordinary relation map; one initializer per graph mode
(SHA-256, relation-row count, graph COMPLETE hash, recipe); the typed-input hashes and counts; and the
existing ordinary shared run that may be reused only after the reuse check. The typed graph and typed
initializer do not exist yet, so the full protocol requires both hashes; no placeholder hash is ever written.

The ordinary-only scope writes a distinct protocol (clmpt-typed-pilot-v1-ordinary-only) with the same recipe,
bank, typed-input record and ordinary initializer, an explicit unavailable typed initializer (sha256 null,
record null) and only the ordinary conditions admitted. It lets ordinary_and (and, if wanted, ordinary_shared)
run while the typed initializer trains. typed_shared and typed_and are refused under it; they need the full
protocol, written once both typed hashes exist.

    python make_protocol.py --base-protocol suite-query-v2.json --typed-input-dir DIR --bank-dir BANK
        --typed-graph-complete-sha256 H --typed-initializer-sha256 H --output typed-pilot-v1.json
    python make_protocol.py --base-protocol suite-query-v2.json --typed-input-dir DIR --bank-dir BANK
        --ordinary-only --output typed-pilot-v1-ordinary-only.json
"""
import argparse
import hashlib
import json
from pathlib import Path


BASE_PROTOCOL_SHA256 = '9379ebe92cb4755551a489625db504511ca70e6f273b4729ec553bef5e9c5d18'
BANK_COMPLETE_SHA256 = '8f34c9d29efa42d07353d6b51ee190b24901da9f7ba738368c5d75543c5521ec'
TYPED_MANIFEST_FORMAT = 'pf-typed-input-spec-v1'
ORDINARY_GRAPH_COMPLETE_SHA256 = 'b513ed398d9f94eeb599871c2aeefca69ba5ce089817756b7fbbf3ca8f1eb9d3'
ORDINARY_INITIALIZER_SHA256 = '805e43242976409593cbb3afeb89689cfcb7fe6206c3da09a425d73d155e70b1'
RECIPE_KEYS = {'taxonomy_mode': 'original', 'cohort': 'main', 'modality': 'PF', 'fold': 0, 'pretrain_seed': 0,
               'pretrain_learning_rate': 0.2, 'pretrain_regularization': 0.05, 'initializer_update_budget': 1055750}
FROZEN_REUSE = {
    'experiment_id': 'main-PF-f0-qs0-full13-shared',
    'config_sha256': '8048cbd8e5eeb0ef3d100e01d4e62cb65147b477ac23db8b681c4bc9ee147153',
    'protocol_sha256': BASE_PROTOCOL_SHA256,
    'training_complete_sha256': 'da118680201ce77bc08a83d274948a0c6ee1431d5fc4c05610067b958b73f431',
    'pretrained_sha256': ORDINARY_INITIALIZER_SHA256,
    'selected_steps': {'calibrated': 4500, 'raw': 2500},
    'metadata_source': 'notes/experiment-roadmap-20261123/execution/completion-20261124/batch-0019/evidence/ibex-meta.json',
    'admission': 'only after make_config.py reuse passes on the retained bytes; otherwise run ordinary_shared with this package',
}
CONDITIONS = {
    'ordinary_shared': {'graph_mode': 'ordinary', 'encoder': 'shared', 'readout': 'joint_query_cosine', 'new_run': False},
    'ordinary_and': {'graph_mode': 'ordinary', 'encoder': 'and_product', 'readout': 'mean_log_sigmoid_branch_cosine_inner_t1', 'new_run': True},
    'typed_shared': {'graph_mode': 'typed', 'encoder': 'shared', 'readout': 'joint_query_cosine', 'new_run': True},
    'typed_and': {'graph_mode': 'typed', 'encoder': 'and_product', 'readout': 'mean_log_sigmoid_branch_cosine_inner_t1', 'new_run': True},
}
SCOPES = {
    'full': {'protocol_id': 'clmpt-typed-pilot-v1', 'admitted_conditions': sorted(CONDITIONS)},
    'ordinary_only': {'protocol_id': 'clmpt-typed-pilot-v1-ordinary-only',
                      'admitted_conditions': sorted(name for name, spec in CONDITIONS.items() if spec['graph_mode'] == 'ordinary')},
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def hexdigest(value):
    assert isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value), value
    return value


def build(base_protocol, typed_input_dir, bank_dir, typed_graph_complete_sha256=None, typed_initializer_sha256=None, scope='full'):
    if scope == 'full':
        assert typed_graph_complete_sha256 is not None and typed_initializer_sha256 is not None, 'the full protocol requires both typed hashes'
    else:
        assert scope == 'ordinary_only' and typed_graph_complete_sha256 is None and typed_initializer_sha256 is None, 'the ordinary-only protocol takes no typed hashes'
    base_path, typed_dir, bank_dir = Path(base_protocol), Path(typed_input_dir), Path(bank_dir)
    assert sha(base_path) == BASE_PROTOCOL_SHA256, 'base protocol is not the pinned suite-query-v2'
    base = json.loads(base_path.read_text())
    production = base['production_recipe']
    assert production['learning_rate'] == 0.0001 and production['temperature'] == 0.1 and base['query_weight_decay'] == 0.0001
    assert production['initializer_recipe'] == {key: RECIPE_KEYS[key] for key in ('pretrain_learning_rate', 'pretrain_regularization', 'initializer_update_budget')}
    assert base['purposes']['production'] == {'evaluation_every_updates': 500, 'maximum_steps': [20000]}
    mixture = base['mixtures']['F13_sqrt']
    assert mixture['ontology_slots'] == 96 and mixture['profile_slots'] == 32 and mixture['negatives'] == 128
    manifest_path = typed_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['format'] == TYPED_MANIFEST_FORMAT and manifest['test_access'] is False
    for name, digest in manifest['files_sha256'].items():
        assert sha(typed_dir / name) == digest, name
    assert manifest['ordinary_complete_sha256'] == ORDINARY_GRAPH_COMPLETE_SHA256
    assert manifest['entities'] == 239552 and manifest['relation_rows'] == 664 and manifest['added_forward_triples'] == 118153
    assert sha(bank_dir / 'COMPLETE.json') == BANK_COMPLETE_SHA256
    bank = json.loads((bank_dir / 'bank.json').read_text())
    record = dict(base['admitted_banks'][BANK_COMPLETE_SHA256])
    assert record['fold'] == 0 and record['taxonomy_mode'] == 'original' and 'PF' in record['admitted_modalities']
    assert bank['num_entities'] == record['entity_count'] == manifest['entities']
    record.update({'purpose_admitted': ['qualification', 'pilot'], 'ordinary_relation_rows': bank['num_relations'], 'relations': bank['relations']})
    assert bank['num_relations'] == 624
    ordinary = {**RECIPE_KEYS, 'graph_mode': 'ordinary', 'graph_complete_sha256': ORDINARY_GRAPH_COMPLETE_SHA256}
    if scope == 'full':
        typed_initializer = {'status': 'available', 'sha256': hexdigest(typed_initializer_sha256), 'num_relations': manifest['relation_rows'],
                             'record': {**RECIPE_KEYS, 'graph_mode': 'typed', 'graph_complete_sha256': hexdigest(typed_graph_complete_sha256)}}
    else:
        typed_initializer = {'status': 'unavailable', 'sha256': None, 'num_relations': manifest['relation_rows'], 'record': None,
                             'reason': 'typed graph and typed ComplEx initializer not yet complete; typed conditions require the full protocol'}
    typed_inputs = {'format': manifest['format'], 'manifest_sha256': sha(manifest_path),
                    'annotation_lookup_sha256': manifest['files_sha256']['annotation-lookup.json'], 'relations_sha256': manifest['files_sha256']['relations.json'],
                    'typed_tsv_sha256': manifest['typed_tsv_sha256'], 'projection_manifest_sha256': manifest['projection_manifest_sha256'],
                    'ordinary_graph_complete_sha256': ORDINARY_GRAPH_COMPLETE_SHA256, 'ordinary_relation_rows': 624, 'typed_relation_rows': manifest['relation_rows'],
                    'forward_facts': manifest['added_forward_triples'], 'annotated_phenotypes': manifest['annotated_phenotypes']}
    return {
        'status': 'FROZEN',
        'protocol_id': SCOPES[scope]['protocol_id'],
        'scope': scope,
        'status_note': ('PF fold 0 seed 0 typed-information x aggregation diagnostic. Four conditions; three new query runs plus reuse of the existing '
                        'ordinary shared run if the reuse check passes. Frozen production recipe, no HPO, VALIDATION only.') if scope == 'full' else
                       ('Ordinary-only scope of the PF fold 0 seed 0 typed-information x aggregation diagnostic: same frozen recipe, bank and ordinary '
                        'initializer as the full protocol; only ordinary conditions admitted; typed initializer unavailable. VALIDATION only.'),
        'derived_from': {'suite_query_v2_sha256': BASE_PROTOCOL_SHA256, 'typed_input_manifest_sha256': sha(manifest_path), 'bank_complete_sha256': BANK_COMPLETE_SHA256},
        'seeds': [0],
        'encoders': ['shared', 'and_product'],
        'conditions': CONDITIONS,
        'admitted_conditions': SCOPES[scope]['admitted_conditions'],
        'and_inner_temperature': 1.0,
        'and_limitations': 'Bounded cosine inside log_sigmoid with inner temperature 1.0, unlike ULTRA logits; effective curvature and gradient scale differ. '
                           'C/D change query topology (one disease variable per branch) and readout together; not an isolated operator comparison.',
        'curricula': {'full13': base['curricula']['full13']},
        'mixtures': {'F13_sqrt': mixture},
        'recipe': {'learning_rate': production['learning_rate'], 'temperature': production['temperature'], 'weight_decay': base['query_weight_decay'],
                   'curriculum': 'full13', 'mixture_id': 'F13_sqrt', 'source_trajectory': production['source_trajectory']},
        'purposes': {'qualification': base['purposes']['qualification'], 'pilot': base['purposes']['production']},
        'maximum_seconds': base['maximum_seconds'],
        'checkpoint_retention': base['checkpoint_retention'],
        'log_negative_ids': base['log_negative_ids'],
        'admitted_banks': {BANK_COMPLETE_SHA256: record},
        'initializers': {
            'ordinary': {'status': 'available', 'sha256': ORDINARY_INITIALIZER_SHA256, 'num_relations': 624, 'record': ordinary},
            'typed': typed_initializer,
        },
        'typed_inputs': typed_inputs,
        'frozen_reuse': {'ordinary_shared': FROZEN_REUSE},
        'reference_hashes': base['reference_hashes'],
        'selection': {'per_trajectory': base['selection']['per_trajectory'], 'empty_control': 'descriptive only; never used for selection', 'test_access': False},
        'test_access': False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-protocol', required=True)
    parser.add_argument('--typed-input-dir', required=True)
    parser.add_argument('--bank-dir', required=True)
    parser.add_argument('--typed-graph-complete-sha256')
    parser.add_argument('--typed-initializer-sha256')
    parser.add_argument('--ordinary-only', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    assert not output.exists(), 'refusing to overwrite %s' % output
    protocol = build(args.base_protocol, args.typed_input_dir, args.bank_dir, args.typed_graph_complete_sha256, args.typed_initializer_sha256,
                     scope='ordinary_only' if args.ordinary_only else 'full')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output.resolve()), 'sha256': sha(output)}))


if __name__ == '__main__':
    main()
