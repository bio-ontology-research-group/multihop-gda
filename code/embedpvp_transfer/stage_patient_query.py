"""Stage a reviewable patient-variant validation adapter; no jobs or model training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--patient-validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decision', type=Path, required=True)
    args = parser.parse_args()
    decision = read(args.decision)
    assert decision['validation'] == {'all_patients': 447, 'recoverable': 434, 'missing_causal': 13}
    assert decision['training_changed'] is False and decision['no_HPO'] is True and decision['CADD_deferred'] is True
    output = args.output.resolve()
    assert not output.exists()
    packet = args.packet.resolve()
    patient = args.patient_validation.resolve()
    for name, digest in read(patient / 'COMPLETE.json')['files'].items():
        assert sha(patient / name) == digest
    bank = read(packet / 'bank-native1931-proposal/bank.json')
    original_training = json.dumps(bank['training_profiles'], sort_keys=True)
    original_domain = list(bank['training_gene_ids'])
    bank['patient_validation_candidates'] = read(patient / 'patient-validation.json')
    bank['candidate_ids'] = read(patient / 'score-gene-domain.json')
    bank['score_domain_semantics'] = 'represented validation candidate gene union; not a ranking pool'
    bank['clinical_ranking_unit'] = 'variant_per_patient'
    bank['absent_causal_policy'] = 'miss_zero_hits_zero_RR_mean_rank_recoverable_only'
    bank['endpoint_decision_sha256'] = sha(args.decision)
    bank['candidate_provenance_limitation'] = decision['provenance_limitation']
    bank['patient_validation_complete_sha256'] = sha(patient / 'COMPLETE.json')
    assert json.dumps(bank['training_profiles'], sort_keys=True) == original_training
    assert bank['training_gene_ids'] == original_domain and len(original_domain) == 1931
    assert [row['case_id'] for row in bank['patient_validation_candidates']] == [row['case_id'] for row in bank['validation']]
    output.mkdir(parents=True)
    shutil.copytree(packet / 'worker/query', output / 'worker/query')
    worker = output / 'worker/query/code'
    shutil.copy2(Path(__file__).with_name('patient_metrics.py'), worker / 'patient_metrics.py')
    evaluator = (worker / 'evaluate.py').read_text()
    start, end = evaluator.index('def metrics_for('), evaluator.index('def evaluate(')
    evaluator = evaluator[:start] + 'from patient_metrics import metrics_for\n\n\n' + evaluator[end:]
    old = "'score_semantics': np.array(SCORE_SEMANTICS[model.encoder])}"
    new = "'score_semantics': np.array(SCORE_SEMANTICS[model.encoder]), 'validation_case_ids': np.array([row['case_id'] for row in rows])}"
    assert evaluator.count(old) == 1
    evaluator = evaluator.replace(old, new)
    evaluator = evaluator.replace("'encoder': model.encoder, 'score_semantics': SCORE_SEMANTICS[model.encoder], 'counts':", "'clinical_ranking_unit': 'variant_per_patient', 'candidate_input_sha256': bank['patient_validation_complete_sha256'], 'encoder': model.encoder, 'score_semantics': SCORE_SEMANTICS[model.encoder], 'counts':")
    (worker / 'evaluate.py').write_text(evaluator)
    trainer = (worker / 'train.py').read_text()
    old = "    assert all(set(row['gene_ids']) <= candidates for row in bank['validation']), 'validation targets must lie in the ranking pool'"
    new = "    assert bank['clinical_ranking_unit'] == 'variant_per_patient'\n    assert bank['absent_causal_policy'] == 'miss_zero_hits_zero_RR_mean_rank_recoverable_only'\n    assert [row['case_id'] for row in bank['patient_validation_candidates']] == [row['case_id'] for row in bank['validation']]"
    assert trainer.count(old) == 1
    trainer = trainer.replace(old, new)
    old = "'metrics.py', 'state_compare.py')"
    assert trainer.count(old) == 1
    trainer = trainer.replace(old, "'metrics.py', 'state_compare.py', 'patient_metrics.py')")
    (worker / 'train.py').write_text(trainer)
    data = output / 'bank'
    write(data / 'bank.json', bank)
    ids = sorted(bank['training_gene_ids'])
    candidates = set(bank['candidate_ids'])
    domain = {'source': 'training_gene_ids', 'count': len(ids), 'sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(), 'outside_candidate_pool': len(set(ids) - candidates), 'candidates_outside_universe': len(candidates - set(ids))}
    write(data / 'COMPLETE.json', {'files': {'bank.json': sha(data / 'bank.json')}, 'training_gene_domain': domain, 'clinical_ranking_unit': 'variant_per_patient', 'patient_validation_complete_sha256': sha(patient / 'COMPLETE.json'), 'test_access': False})
    protocol = read(packet / 'query-protocol-draft.json')
    protocol['status'] = 'REVIEW_REQUIRED_APPROVED_PATIENT_ENDPOINT_IMPLEMENTED'
    protocol['candidate_filter_status'] = 'EXISTING_IDENTICAL_LISTS_USER_APPROVED_PROVENANCE_UNCERTAIN'
    protocol['endpoint_decision_sha256'] = sha(args.decision)
    protocol['candidate_provenance_limitation'] = decision['provenance_limitation']
    protocol['status_note'] = 'Patient-specific variant validation is an explicit dataset/task adaptation. Model, loss, sampler, update budget, per-gene VAL-LOO and ownstep0 checkpoint selectors retain frozen paper recipe; no HPO or CADD.'
    protocol['clinical_ranking_unit'] = 'variant_per_patient'
    protocol['primary_selection_head'] = 'calibrated'
    protocol['absent_causal_policy'] = 'miss_zero_hits_zero_RR_mean_rank_recoverable_only'
    protocol['purposes']['qualification'] = {'maximum_steps': [200], 'evaluation_every_updates': 200}
    protocol['admitted_banks'] = {sha(data / 'COMPLETE.json'): {'taxonomy_mode': 'original', 'fold': 0, 'cohort': 'main', 'modality': 'PFS', 'admitted_modalities': ['PFS'], 'purpose_admitted': ['production'], 'entity_count': bank['num_entities'], 'candidate_genes': len(candidates), 'validation_cases': 447, 'validation_associations': 447, 'clinical_training_gene_domain': domain}}
    write(output / 'query-protocol-draft.json', protocol)
    changes = {}
    for name in ['train.py', 'evaluate.py', 'patient_metrics.py']:
        original = packet / 'worker/query/code' / name
        changes[name] = {'original_sha256': sha(original) if original.exists() else None, 'adapted_sha256': sha(worker / name)}
    write(output / 'ADAPTER.json', {'status': 'REVIEW_REQUIRED', 'changes': changes, 'unchanged_sources': {name: sha(worker / name) for name in ['model.py', 'original_model.py', 'packed_encode.py', 'sampler.py', 'metrics.py', 'state_compare.py']}, 'clinical_training_domain_preserved': domain, 'patient_validation_complete_sha256': sha(patient / 'COMPLETE.json'), 'raw_score_columns': len(candidates), 'validation_patients': 447, 'test_access': False, 'cadd_used': False, 'jobs_submitted': 0})
    print(json.dumps({'output': str(output), 'raw_score_columns': len(candidates), 'status': protocol['status']}))


if __name__ == '__main__':
    main()
