"""Prepare an isolated fixed-recipe EmbedPVP transfer without training or TEST scoring."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), str(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def verify(directory):
    manifest = read(directory / 'COMPLETE.json')
    for name, digest in manifest['files'].items():
        assert sha(directory / name) == (digest['sha256'] if isinstance(digest, dict) else digest), name
    return sha(directory / 'COMPLETE.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedpvp-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = args.embedpvp_root.resolve()
    output = args.output.resolve()
    assert not output.exists(), 'Use a fresh preparation directory'
    suite = Path(__file__).resolve().parents[1] / 'clmpt_suite'
    graph = source / 'data/clmpt/q0_pfe_20261116/graph'
    core = source / 'data/clmpt/q0_pfe_20261116/bank'
    replay = source / 'data/clmpt/replay_pfe_20261117/bank'
    identities = {str(p): verify(p) for p in (graph, core, replay)}
    vocabulary = read(graph / 'vocabulary.json')
    audit = read(graph / 'audit.json')
    bank = read(core / 'bank.json')
    other = read(replay / 'bank.json')
    assert bank['data_complete_sha256'] == identities[str(graph)]
    assert bank['num_entities'] == len(vocabulary['entities']) == 201308
    assert bank['num_relations'] == len(vocabulary['relations']) == 580
    assert audit['training_triples'] == 3574462 and audit['heldout_case_nodes'] == 0
    assert len(bank['candidate_ids']) == 1931
    assert len(bank['reference_cases']) == len({r['case_id'] for r in bank['reference_cases']}) == 2450
    assert len(bank['validation']) == len({r['case_id'] for r in bank['validation']}) == 447
    assert not ({r['case_id'] for r in bank['validation']} & set(vocabulary['entities']))
    assert not ({r['case_id'] for r in bank['validation']} & {r['case_id'] for r in bank['reference_cases']})
    assert len(bank['ontology_queries']) == 152332 and len(other['additional_ontology_queries']) == 7431
    for key in ('candidate_ids', 'class_ids', 'hp_ids', 'num_entities', 'num_relations', 'relations', 'training_profiles', 'validation', 'reference_cases'):
        assert bank[key] == other[key], key
    hp_genes = defaultdict(set)
    for row in bank['training_profiles']:
        for hp in row['hp_ids']:
            hp_genes[hp].update(row['answers'])
    for row in bank['training_profiles']:
        known = set(row['answers']).union(*(hp_genes[hp] for hp in row['hp_ids']))
        assert known == set(row['negative_known']), 'TRAIN phenotype-overlap mask differs'
        assert set(row['answers']) <= set(bank['candidate_ids'])
    bank['additional_ontology_queries'] = other['additional_ontology_queries']
    bank['training_gene_ids'] = list(bank['candidate_ids'])
    counts = Counter(row['type'] for row in bank['ontology_queries'] + bank['additional_ontology_queries'])
    bank['ontology_patterns'] = [{'type': kind, 'groups': count} for kind, count in sorted(counts.items())]
    assert len(counts) == 13
    output.mkdir(parents=True)
    for stage, names in [('pretrain', ['train.py', 'complex_model.py', 'state_compare.py', 'make_config.py']), ('query/code', ['train.py', 'model.py', 'original_model.py', 'packed_encode.py', 'sampler.py', 'evaluate.py', 'metrics.py', 'state_compare.py', 'make_config.py'])]:
        target = output / 'worker' / stage
        target.mkdir(parents=True)
        for name in names:
            shutil.copy2(suite / stage / name, target / name)
    shutil.copytree(suite / 'query/references', output / 'worker/query/references')
    shutil.copytree(graph, output / 'graph')
    write(output / 'bank-native1931-proposal/bank.json', bank)
    write(output / 'bank-native1931-proposal/COMPLETE.json', {'status': 'PREPARED_PENDING_POOL_DECISION', 'files': {'bank.json': sha(output / 'bank-native1931-proposal/bank.json')}, 'source_complete_sha256': identities, 'clinical_training_domain': 'original native1931 candidate universe; explicit proposal only'})
    protocol = read(suite / 'pretrain/protocols/suite-pretrain-v1.json')
    recipe = 'plr0.2-n3r0.05-u1055750'
    protocol.update(protocol_id='clmpt-suite-pretrain-embedpvp-pfs-20261221', status_note='Fresh fixed paper-recipe transfer; no HPO; graph independent of later ranking-pool decision.', seeds=[0], production_recipe_id=recipe)
    protocol['recipes'] = {recipe: protocol['recipes'][recipe]}
    graph_id = sha(output / 'graph/COMPLETE.json')
    protocol['admitted_graphs'] = {graph_id: {'taxonomy_mode': 'original', 'modality': 'PFS', 'fold': 0, 'cohort': 'main', 'training_triples': 3574462, 'entity_count': 201308, 'relation_count': 580, 'purpose_admitted': ['qualification', 'production'], 'provenance': 'EmbedPVP frozen clinical TRAIN split; fold0 is an adapter identifier, not a new split'}}
    write(output / 'pretrain-protocol.json', protocol)
    config = {'experiment_id': 'embedpvp-pfs-s0-plr0.2-n3r0.05-r400-b1000-u1055750', 'purpose': 'production', 'protocol_path': str(output / 'pretrain-protocol.json'), 'protocol_sha256': sha(output / 'pretrain-protocol.json'), 'source_hashes': {name: sha(output / 'worker/pretrain' / name) for name in ('train.py', 'complex_model.py', 'state_compare.py')}, 'data_dir': str(output / 'graph'), 'data_complete_sha256': graph_id, 'graph': {'taxonomy_mode': 'original', 'modality': 'PFS', 'fold': 0, 'cohort': 'main'}, 'recipe_id': recipe, 'seed': 0, 'learning_rate': .2, 'regularization': .05, 'maximum_steps': 1055750, 'milestone_updates': [1055750], 'training_triples': 3574462, 'entity_count': 201308, 'relation_count': 580, 'steps_per_epoch': 3575, 'strict_deterministic_algorithms': True, 'rolling_full_checkpoints': 2, 'checkpoint_every_updates': 50000, 'checkpoint_every_seconds': 1800, 'maximum_seconds': 10200, **protocol['fixed']}
    write(output / 'pretrain-config.json', config)
    query_protocol = read(suite / 'query/protocols/suite-query-v1.json')
    query_protocol.update(status='DRAFT_PENDING_POOL_AND_CLINICAL_EVALUATOR_REVIEW', protocol_id='clmpt-suite-query-embedpvp-pfs-20261221', seeds=[0], encoders=['shared'], query_learning_rates=[.0001], temperatures=[.1], admitted_banks={}, production_recipe={'initializer_recipe': {'pretrain_learning_rate': .2, 'pretrain_regularization': .05, 'initializer_update_budget': 1055750}, 'learning_rate': .0001, 'temperature': .1})
    query_protocol['purposes'] = {'production': {'maximum_steps': [20000], 'evaluation_every_updates': 500}}
    query_protocol['selection'] = {'per_trajectory': query_protocol['selection']['per_trajectory'], 'test_access': False}
    query_protocol.pop('hpo_initializer_recipes', None)
    query_protocol['status_note'] = 'Not executable before explicit ranking-pool acceptance, native1931 training-domain acceptance and absent-target evaluator review. Selection uses own VALIDATION LOO, not historical TRAIN calibration. Fixed-TRAIN inference follows frozen-model acceptance.'
    write(output / 'query-protocol-draft.json', query_protocol)
    sources = {str(p.relative_to(output)): sha(p) for p in sorted((output / 'worker').rglob('*.py'))}
    write(output / 'PREPARATION.json', {'source_complete_sha256': identities, 'files': {str(p.relative_to(output)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted((output / 'graph').iterdir())}, 'source_parity': sources, 'ontology_pattern_groups': counts, 'clinical_mask_recomputed_exact': True, 'training_profiles': len(bank['training_profiles']), 'training_cases': 2450, 'validation_cases': 447, 'test_scored': False, 'query_status': 'PENDING_POOL_AND_EVALUATOR_REVIEW', 'pretrain_status': 'PREPARED_FRESH_PRODUCTION_CONFIG', 'numeric_storage_estimate': {'model_fp32_bytes': (201308 + 580) * 800 * 4, 'two_full_plus_atomic_save_lower_bound_bytes': 3 * 2 * (201308 + 580) * 800 * 4, 'minimum_free_required_by_worker_bytes': 5 * 1024**3}})
    print(json.dumps({'prepared': str(output), 'pretrain_config': str(output / 'pretrain-config.json'), 'query_status': query_protocol['status']}))


if __name__ == '__main__':
    main()
