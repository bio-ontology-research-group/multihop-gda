"""Freeze label-independent TRAIN profiles for bounded readout cost measurement."""
import argparse
from pathlib import Path

from compositional_gda.common import read_json, sha, write_json
from compositional_gda.data import PreparedData


def prepare(bank_dir, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    bank_dir = Path(bank_dir)
    bank = read_json(bank_dir / 'bank.json')
    data = PreparedData(bank['prepared_data'])
    if data.identity_sha256 != bank['prepared_identity_sha256']:
        raise ValueError('Readout-cost prepared source differs')
    train = sorted({d for _, d in data.rows['training']})
    profiles = {d: sorted(set(data.profiles[d])) for d in train}
    selected = []
    for target in (1, 10, 25, 41):
        disease = min((d for d in train if d not in selected), key=lambda d: (abs(len(profiles[d]) - target), d))
        selected.append(disease)
    validation, _ = data.validation_panel(32)
    payload = {'format': 'TRAIN-readout-cost-inputs-v1', 'bank_complete_sha256': sha(bank_dir / 'COMPLETE.json'),
               'source_sha256': sha(__file__), 'prepared_identity_sha256': data.identity_sha256,
               'profiles': [{'TRAIN_disease': d, 'anchors': [bank['entities'][p] for p in profiles[d]],
                             'arity': len(profiles[d])} for d in selected],
               'forward_relations': [data.relations['associated_with'], data.relations['has_symptom']],
               'inverse_relations': [data.relations['inverse:has_symptom'], data.relations['inverse:associated_with']],
               'target_panel_profile_lengths': [len(set(data.profiles[d])) for d in validation],
               'target_scope': 'Existing fixed32 validation panel cardinalities only; no validation neural forwards, answers or model tuning',
               'profile_selection': 'TRAIN membership plus nearest arities1,10,25,41, lexical ties; no model scores/positive gene content'}
    write_json(output, payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.bank, args.output)
