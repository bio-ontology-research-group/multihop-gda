"""Admit one explicit evaluation pool and fresh initializer to the fixed clinical query recipe."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys

from prepare import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--candidate-id-json', type=Path, required=True)
    parser.add_argument('--pool-name', required=True)
    parser.add_argument('--accept-native1931-training-domain', action='store_true', required=True)
    parser.add_argument('--accept-clinical-evaluator', action='store_true', required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--pretrain-run', type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    assert re.fullmatch(r'[A-Za-z0-9_-]+', args.pool_name)
    pretrain_run = args.pretrain_run.resolve()
    complete = read(pretrain_run / 'COMPLETE.json')
    identity = read(pretrain_run / 'identity.json')
    identity_digest = hashlib.sha256((json.dumps(identity, sort_keys=True, indent=2) + '\n').encode()).hexdigest()
    assert identity_digest == complete['identity_sha256']
    assert complete['steps'] == 1055750 and complete['seed'] == 0
    assert complete['recipe_id'] == 'plr0.2-n3r0.05-u1055750'
    pretrained = args.pretrained.resolve()
    model_name = complete['initializer_model']
    assert pretrained == (pretrain_run / model_name).resolve()
    assert sha(pretrained) == complete['files'][model_name]
    original = read(packet / 'pretrain-config.json')
    for key in ('source_hashes', 'data_complete_sha256', 'recipe_id', 'seed', 'learning_rate', 'regularization', 'maximum_steps'):
        assert identity['config'][key] == original[key], key
    worker = packet / 'worker/query/code'
    pool = read(args.candidate_id_json)
    assert pool and all(type(value) is int for value in pool) and len(pool) == len(set(pool))
    bank = read(packet / 'bank-native1931-proposal/bank.json')
    assert len(bank['training_gene_ids']) == 1931
    assert min(pool) >= 0 and max(pool) < bank['num_entities']
    entities = read(packet / 'graph/vocabulary.json')['entities']
    gene_ids = {value for name, value in entities.items() if re.fullmatch(r'http://mowl\.borg/[0-9]+', name)}
    assert set(pool) <= gene_ids, 'Evaluation pool must contain numeric gene identifiers only'
    bank['candidate_ids'] = pool
    bank['absent_target_policy'] = 'expected_rank_(pool_size+1)/2_keepall'
    bank['evaluation_pool_name'] = args.pool_name
    data = packet / ('bank-' + args.pool_name)
    write(data / 'bank.json', bank)
    write(data / 'COMPLETE.json', {'files': {'bank.json': sha(data / 'bank.json')}, 'status': 'ADMITTED_EXPLICIT_POOL', 'source_candidate_ids_sha256': sha(args.candidate_id_json), 'training_domain': 'native1931 retained by explicit acceptance', 'test_access': False})
    metric = (worker / 'metrics.py').read_text()
    start = metric.index('def measure(')
    end = metric.index('def selector(', start)
    metric = metric[:start] + 'from clinical_metrics import measure\n\n\n' + metric[end:]
    (worker / 'metrics.py').write_text(metric)
    shutil.copy2(Path(__file__).with_name('clinical_metrics.py'), worker / 'clinical_metrics.py')
    shutil.copy2(Path(__file__).resolve().parents[1] / 'embedpvp_baselines/evaluate.py', worker / 'common_evaluate.py')
    trainer = (worker / 'train.py').read_text()
    old = "    assert all(set(row['gene_ids']) <= candidates for row in bank['validation']), 'validation targets must lie in the ranking pool'"
    new = "    assert bank['absent_target_policy'] == 'expected_rank_(pool_size+1)/2_keepall'"
    assert trainer.count(old) == 1
    trainer = trainer.replace(old, new)
    old = "'metrics.py', 'state_compare.py')"
    new = "'metrics.py', 'state_compare.py', 'clinical_metrics.py', 'common_evaluate.py')"
    assert trainer.count(old) == 1
    (worker / 'train.py').write_text(trainer.replace(old, new))
    protocol = read(packet / 'query-protocol-draft.json')
    protocol['status'] = 'FROZEN'
    protocol['status_note'] = 'Explicit pool and clinical evaluator accepted; native1931 TRAIN domain retained; fixed current paper recipe, one seed, no HPO, no TEST.'
    ids = sorted(bank['training_gene_ids'])
    domain = {'source': 'training_gene_ids', 'count': len(ids), 'sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(), 'outside_candidate_pool': len(set(ids) - set(pool)), 'candidates_outside_universe': len(set(pool) - set(ids))}
    protocol['admitted_banks'] = {sha(data / 'COMPLETE.json'): {'taxonomy_mode': 'original', 'fold': 0, 'cohort': 'main', 'modality': 'PFS', 'admitted_modalities': ['PFS'], 'purpose_admitted': ['production'], 'entity_count': bank['num_entities'], 'candidate_genes': len(pool), 'validation_cases': 447, 'validation_associations': sum(len(row['gene_ids']) for row in bank['validation']), 'clinical_training_gene_domain': domain}}
    protocol_path = packet / 'query-protocol.json'
    write(protocol_path, protocol)
    sys.path.insert(0, str(worker))
    import make_config
    initializer = {'taxonomy_mode': 'original', 'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'pretrain_seed': 0, 'pretrain_learning_rate': .2, 'pretrain_regularization': .05, 'initializer_update_budget': 1055750}
    config = make_config.build_config(protocol_path, 'production', 'embedpvp-pfs-s0-shared-full13-qlr0.0001-temp0.1-u20000-pool' + args.pool_name, data, args.pretrained, initializer, 0, 'shared', 'full13', .0001, .1, maximum_seconds=10200)
    make_config.write_config(config, packet / 'query-config.json')
    receipt = make_config.validate_config(packet / 'query-config.json')
    write(packet / 'QUERY-ADMISSION.json', receipt)
    print(json.dumps({'config': str(packet / 'query-config.json'), 'passed': receipt['passed']}))


if __name__ == '__main__':
    main()
