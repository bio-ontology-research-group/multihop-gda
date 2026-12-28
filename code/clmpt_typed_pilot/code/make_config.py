"""Config builder, validator and reuse check for the typed PF pilot.

Adapted from code/clmpt_suite/query/code/make_config.py (sha256 021ec81c...). The recipe, initializer and
typed-input identities come from the clmpt-typed-pilot protocol; a config names one condition. Graph mode,
encoder, readout, AND inner temperature and the typed-input record hash are config fields, so they enter the
run identity (identity.json hashes the whole config).

    python make_config.py build    --protocol P --condition typed_and --data-dir BANK --pretrained CKPT
                                   [--typed-lookup L --typed-relations R] [--purpose pilot] --output CONFIG.json
    python make_config.py plan     --protocol P --data-dir BANK --ordinary-pretrained CKPT --typed-pretrained CKPT
                                   --typed-lookup L --typed-relations R --output-dir DIR [--include-ordinary-shared]
    python make_config.py validate --config CONFIG.json [--skip-pretrained-hash] --output RECEIPT.json
    python make_config.py reuse    --protocol P --config EXISTING_CONFIG.json [--complete EXISTING_COMPLETE.json] --output RECEIPT.json
"""
import argparse
import json
from pathlib import Path

import torch

from model import READOUTS
from train import INITIALIZER_KEYS, REFERENCE_FILES, RETENTION, SOURCE_FILES, canonical, check_bank, check_config, check_initializer_available, sha, typed_spec
from typed_anchor import load_lookup

HERE = Path(__file__).resolve().parent
NEW_CONDITIONS = ('ordinary_and', 'typed_shared', 'typed_and')
SCIENTIFIC_REUSE_FIELDS = ('data_complete_sha256', 'pretrained_sha256', 'seed', 'sampler_seed', 'encoder', 'curriculum', 'ontology_loss', 'mixture_id', 'mixture',
                           'learning_rate', 'temperature', 'weight_decay', 'maximum_steps', 'evaluation_every_updates', 'rank', 'batch_size',
                           'profile_batch_size', 'negative_sample_size', 'optimizer', 'transformer_layers', 'heads', 'dropout', 'dtype',
                           'strict_deterministic_algorithms', 'checkpoint_retention', 'reference_hashes')
CANONICAL_KEYS = ('experiment_id', 'phase', 'purpose', 'protocol_path', 'protocol_sha256', 'source_hashes', 'reference_hashes', 'data_dir',
                  'data_complete_sha256', 'pretrained_checkpoint', 'pretrained_sha256', 'initializer', 'seed', 'sampler_seed', 'condition', 'graph_mode',
                  'encoder', 'readout', 'and_inner_temperature', 'typed_inputs_sha256', 'typed_annotation_lookup_path', 'typed_relations_path', 'curriculum',
                  'ontology_loss', 'mixture_id', 'mixture', 'learning_rate', 'temperature', 'maximum_steps', 'evaluation_every_updates', 'maximum_seconds',
                  'dtype', 'strict_deterministic_algorithms', 'rank', 'batch_size', 'profile_batch_size', 'negative_sample_size', 'optimizer', 'weight_decay',
                  'transformer_layers', 'heads', 'dropout', 'checkpoint_retention', 'log_negative_ids', 'test_evaluation')


def source_hashes():
    return {name: sha(HERE / name) for name in SOURCE_FILES}


def reference_hashes():
    return {name: sha(HERE.parent / 'references' / name) for name in REFERENCE_FILES}


def experiment_name(condition, purpose):
    return ('pilot' if purpose == 'pilot' else 'qual') + '-PF-f0-qs0-full13-' + condition


def build_config(protocol, condition, data_dir, pretrained, purpose='pilot', typed_lookup=None, typed_relations=None, maximum_steps=None,
                 evaluation_every_updates=None, maximum_seconds=13200, pretrained_sha256=None, experiment_id=None, extra=None):
    """Return a config the trainer admits. pretrained_sha256 may be given only from a verified delivery receipt."""
    protocol_path = Path(protocol).resolve()
    rules_protocol = json.loads(protocol_path.read_text())
    spec = rules_protocol['conditions'][condition]
    recipe = rules_protocol['recipe']
    rules = rules_protocol['purposes'][purpose]
    cadence = rules['evaluation_every_updates']
    cadences = cadence if isinstance(cadence, list) else [cadence]
    if evaluation_every_updates is None:
        assert len(cadences) == 1, 'purpose %s admits several evaluation cadences %s; choose one explicitly' % (purpose, cadences)
        evaluation_every_updates = cadences[0]
    if maximum_steps is None:
        assert len(rules['maximum_steps']) == 1, 'purpose %s admits several budgets %s; choose one explicitly' % (purpose, rules['maximum_steps'])
        maximum_steps = rules['maximum_steps'][0]
    assert condition in rules_protocol['admitted_conditions'], 'condition %s is not admitted by protocol %s (scope %s); typed conditions need the full hash-bound protocol' % (
        condition, rules_protocol['protocol_id'], rules_protocol['scope'])
    declared = check_initializer_available(rules_protocol, spec['graph_mode'])
    digest = pretrained_sha256 or sha(pretrained)
    assert digest == declared['sha256'], 'initializer bytes differ from the protocol record for graph mode %s' % spec['graph_mode']
    typed = spec['graph_mode'] == 'typed'
    assert (typed_lookup is not None and typed_relations is not None) == typed, 'typed inputs are required exactly in typed graph mode'
    data = Path(data_dir).resolve()
    curriculum = rules_protocol['curricula'][recipe['curriculum']]
    config = {
        'experiment_id': experiment_id or experiment_name(condition, purpose), 'phase': 'train', 'purpose': purpose,
        'protocol_path': str(protocol_path), 'protocol_sha256': sha(protocol_path),
        'source_hashes': source_hashes(), 'reference_hashes': reference_hashes(),
        'data_dir': str(data), 'data_complete_sha256': sha(data / 'COMPLETE.json'),
        'pretrained_checkpoint': str(Path(pretrained).resolve()), 'pretrained_sha256': digest, 'initializer': dict(declared['record']),
        'seed': 0, 'sampler_seed': 0, 'condition': condition, 'graph_mode': spec['graph_mode'], 'encoder': spec['encoder'], 'readout': READOUTS[spec['encoder']],
        'and_inner_temperature': rules_protocol['and_inner_temperature'],
        'typed_inputs_sha256': canonical(rules_protocol['typed_inputs']) if typed else None,
        'typed_annotation_lookup_path': str(Path(typed_lookup).resolve()) if typed else None,
        'typed_relations_path': str(Path(typed_relations).resolve()) if typed else None,
        'curriculum': recipe['curriculum'], 'ontology_loss': curriculum['ontology_loss'], 'mixture_id': recipe['mixture_id'],
        'mixture': rules_protocol['mixtures'][recipe['mixture_id']], 'learning_rate': recipe['learning_rate'], 'temperature': recipe['temperature'],
        'maximum_steps': maximum_steps, 'evaluation_every_updates': evaluation_every_updates, 'maximum_seconds': maximum_seconds,
        'dtype': 'float32', 'strict_deterministic_algorithms': True, 'rank': 400, 'batch_size': 128, 'profile_batch_size': 32, 'negative_sample_size': 128,
        'optimizer': 'AdamW', 'weight_decay': recipe['weight_decay'], 'transformer_layers': 2, 'heads': 8, 'dropout': .1,
        'checkpoint_retention': RETENTION, 'log_negative_ids': rules_protocol['log_negative_ids'], 'test_evaluation': False,
    }
    assert set(config['initializer']) == set(INITIALIZER_KEYS)
    for key, value in (extra or {}).items():
        assert key not in CANONICAL_KEYS, 'extra key %s would override a canonical key' % key
        config[key] = value
    check_config(config, rules_protocol)
    return config


def validate_config(path, verify_pretrained=True):
    """Recompute every pinned identity of an existing config, including the typed inputs; raise on the first contradiction."""
    path = Path(path)
    config = json.loads(path.read_text())
    receipt = {'config': str(path.resolve()), 'config_sha256': sha(path), 'checks': {}}
    checks = receipt['checks']
    protocol_path = Path(config['protocol_path'])
    assert sha(protocol_path) == config['protocol_sha256'], 'protocol hash mismatch'
    checks['protocol_sha256'] = True
    protocol = json.loads(protocol_path.read_text())
    check_config(config, protocol)
    checks['check_config'] = True
    assert config['source_hashes'] == source_hashes(), {'config': config['source_hashes'], 'actual': source_hashes()}
    checks['source_hashes_match_this_directory'] = True
    assert config['reference_hashes'] == reference_hashes() == protocol['reference_hashes'], 'reference hash mismatch'
    checks['reference_hashes_match_files_and_protocol'] = True
    data = Path(config['data_dir'])
    assert sha(data / 'COMPLETE.json') == config['data_complete_sha256'], 'bank COMPLETE hash mismatch'
    manifest = json.loads((data / 'COMPLETE.json').read_text())
    for name, digest in manifest['files'].items():
        assert sha(data / name) == (digest['sha256'] if isinstance(digest, dict) else digest), name
    checks['bank_files_match_complete'] = True
    bank = json.loads((data / 'bank.json').read_text())
    receipt['clinical_training_gene_domain'] = check_bank(bank, protocol['admitted_banks'][config['data_complete_sha256']], manifest)
    checks['bank_matches_protocol_record'] = True
    declared = protocol['initializers'][config['graph_mode']]
    spec = typed_spec(config, protocol)
    if spec is not None:
        table, typed_receipt = load_lookup(spec, bank['num_entities'], declared['num_relations'], bank['relations'])
        typed_receipt['annotated_clinical_phenotypes'] = len(set(table) & set(bank['hp_ids']))
        receipt['typed_inputs'] = typed_receipt
        checks['typed_inputs'] = True
    if verify_pretrained:
        assert sha(config['pretrained_checkpoint']) == config['pretrained_sha256'], 'pretrained export hash mismatch'
        state = torch.load(config['pretrained_checkpoint'], map_location='cpu', weights_only=False)['model']
        assert tuple(state['embeddings.0.weight'].shape) == (bank['num_entities'], 800)
        assert tuple(state['embeddings.1.weight'].shape) == (declared['num_relations'], 800)
        checks['pretrained_sha256_and_shapes'] = True
    else:
        checks['pretrained_sha256_and_shapes'] = 'skipped'
    receipt['passed'] = True
    return receipt


def reuse_check(protocol_path, config_path, complete_path=None):
    """Scientific identity of an existing ordinary shared run against this protocol.

    Passing means identical data, initializer, recipe, sampler and numerics settings and the recorded hashes.
    It does not prove that the pinned suite code and this package compute the same ordinary shared trajectory.
    """
    protocol = json.loads(Path(protocol_path).read_text())
    record = protocol['frozen_reuse']['ordinary_shared']
    existing = json.loads(Path(config_path).read_text())
    receipt = {'existing_config': str(Path(config_path).resolve()), 'checks': {}}
    checks = receipt['checks']
    checks['config_sha256'] = sha(config_path) == record['config_sha256']
    checks['experiment_id'] = existing['experiment_id'] == record['experiment_id']
    checks['protocol_sha256'] = existing['protocol_sha256'] == record['protocol_sha256']
    checks['purpose_production'] = existing['purpose'] == 'production'
    expected = {'data_complete_sha256': next(iter(protocol['admitted_banks'])), 'pretrained_sha256': protocol['initializers']['ordinary']['sha256'],
                'seed': 0, 'sampler_seed': 0, 'encoder': 'shared', 'curriculum': protocol['recipe']['curriculum'], 'ontology_loss': True,
                'mixture_id': protocol['recipe']['mixture_id'], 'mixture': protocol['mixtures'][protocol['recipe']['mixture_id']],
                'learning_rate': protocol['recipe']['learning_rate'], 'temperature': protocol['recipe']['temperature'], 'weight_decay': protocol['recipe']['weight_decay'],
                'maximum_steps': protocol['purposes']['pilot']['maximum_steps'][0], 'evaluation_every_updates': protocol['purposes']['pilot']['evaluation_every_updates'],
                'rank': 400, 'batch_size': 128, 'profile_batch_size': 32, 'negative_sample_size': 128, 'optimizer': 'AdamW', 'transformer_layers': 2, 'heads': 8,
                'dropout': .1, 'dtype': 'float32', 'strict_deterministic_algorithms': True, 'checkpoint_retention': RETENTION, 'reference_hashes': protocol['reference_hashes']}
    assert set(expected) == set(SCIENTIFIC_REUSE_FIELDS)
    receipt['field_mismatches'] = {key: {'existing': existing.get(key), 'expected': value} for key, value in expected.items() if existing.get(key) != value}
    ordinary = protocol['initializers']['ordinary']['record']
    checks['initializer_recipe'] = all(existing['initializer'][key] == ordinary[key] for key in existing['initializer'])
    if complete_path is not None:
        checks['training_complete_sha256'] = sha(complete_path) == record['training_complete_sha256']
        complete = json.loads(Path(complete_path).read_text())
        checks['selected_steps'] = {name: complete['selection'][name]['step'] for name in ('raw', 'calibrated')} == record['selected_steps']
    else:
        checks['training_complete_sha256'] = 'not supplied'
    receipt['scientific_match'] = not receipt['field_mismatches'] and all(value is True for value in checks.values())
    receipt['code_path_equivalence'] = 'not established by this check; requires the qualification gate in IMPLEMENTATION.md'
    return receipt


def write_config(config, path):
    path = Path(path)
    assert not path.exists(), 'refusing to overwrite %s' % path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + '\n')


def write_receipt(value, path):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build')
    build.add_argument('--protocol', required=True)
    build.add_argument('--condition', required=True)
    build.add_argument('--purpose', default='pilot')
    build.add_argument('--data-dir', required=True)
    build.add_argument('--pretrained', required=True)
    build.add_argument('--pretrained-sha256')
    build.add_argument('--typed-lookup')
    build.add_argument('--typed-relations')
    build.add_argument('--maximum-steps', type=int)
    build.add_argument('--evaluation-every-updates', type=int)
    build.add_argument('--maximum-seconds', type=int, default=13200)
    build.add_argument('--experiment-id')
    build.add_argument('--output', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--protocol', required=True)
    plan.add_argument('--data-dir', required=True)
    plan.add_argument('--ordinary-pretrained', required=True)
    plan.add_argument('--typed-pretrained')
    plan.add_argument('--typed-lookup')
    plan.add_argument('--typed-relations')
    plan.add_argument('--maximum-seconds', type=int, default=13200)
    plan.add_argument('--include-ordinary-shared', action='store_true')
    plan.add_argument('--output-dir', required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('--config', required=True)
    validate.add_argument('--skip-pretrained-hash', action='store_true')
    validate.add_argument('--output', required=True)
    reuse = commands.add_parser('reuse')
    reuse.add_argument('--protocol', required=True)
    reuse.add_argument('--config', required=True)
    reuse.add_argument('--complete')
    reuse.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'build':
        config = build_config(args.protocol, args.condition, args.data_dir, args.pretrained, purpose=args.purpose, typed_lookup=args.typed_lookup,
                              typed_relations=args.typed_relations, maximum_steps=args.maximum_steps, evaluation_every_updates=args.evaluation_every_updates,
                              maximum_seconds=args.maximum_seconds, pretrained_sha256=args.pretrained_sha256, experiment_id=args.experiment_id)
        write_config(config, args.output)
    elif args.command == 'plan':
        admitted = json.loads(Path(args.protocol).read_text())['admitted_conditions']
        conditions = [condition for condition in (('ordinary_shared',) if args.include_ordinary_shared else ()) + NEW_CONDITIONS if condition in admitted]
        typed_arguments = (args.typed_pretrained, args.typed_lookup, args.typed_relations)
        if any(condition.startswith('typed_') for condition in conditions):
            assert all(value is not None for value in typed_arguments), 'this protocol admits typed conditions; give --typed-pretrained, --typed-lookup and --typed-relations'
        else:
            assert all(value is None for value in typed_arguments), 'this protocol admits no typed condition; typed arguments would be ignored'
        written = {}
        for condition in conditions:
            typed = condition.startswith('typed_')
            config = build_config(args.protocol, condition, args.data_dir, args.typed_pretrained if typed else args.ordinary_pretrained,
                                  typed_lookup=args.typed_lookup if typed else None, typed_relations=args.typed_relations if typed else None,
                                  maximum_seconds=args.maximum_seconds)
            path = Path(args.output_dir) / (config['experiment_id'] + '.json')
            write_config(config, path)
            written[condition] = {'path': str(path.resolve()), 'sha256': sha(path)}
        write_receipt({'protocol': str(Path(args.protocol).resolve()), 'protocol_sha256': sha(args.protocol), 'configs': written,
                       'not_admitted_by_protocol': [condition for condition in NEW_CONDITIONS if condition not in admitted],
                       'ordinary_shared': 'included' if args.include_ordinary_shared else 'reuse candidate; run make_config.py reuse'},
                      Path(args.output_dir) / 'plan.json')
    elif args.command == 'validate':
        write_receipt(validate_config(args.config, verify_pretrained=not args.skip_pretrained_hash), args.output)
    else:
        write_receipt(reuse_check(args.protocol, args.config, args.complete), args.output)


if __name__ == '__main__':
    main()
