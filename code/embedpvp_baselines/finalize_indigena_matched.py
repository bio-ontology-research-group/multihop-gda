"""Recover a terminal receipt after native unused infinite selector fields."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    state_receipt = json.loads((args.out / 'STATE.json').read_text())
    state_path = args.out / 'training-state.pt'
    assert state_receipt['sha256'] == sha(state_path)
    assert state_receipt['config_sha256'] == sha(args.config)
    state = torch.load(state_path, map_location='cpu', weights_only=False)
    assert state['epoch'] == state_receipt['epoch'] == 980
    assert state['matched_identity']['config_sha256'] == state_receipt['config_sha256']
    assert state['matched_identity']['source_sha256'] == state_receipt['source_sha256']
    selector = json.loads((args.out / 'selection-state.json').read_text())
    assert state['matched_stopper'] == selector
    assert selector['last_epoch'] == 980 and selector['curr_tolerance'] == 0
    assert math.isfinite(selector['best_val_mr'])
    assert all(selector[k] == math.inf for k in ['best_raw_mr', 'best_cal_mr'])
    best = args.out / 'best-model.pt'
    assert best.exists() and state['matched_evaluation_count'] == 49
    def finite(value):
        if isinstance(value, torch.Tensor):
            assert not (value.is_floating_point() or value.is_complex()) or torch.isfinite(value).all()
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                finite(item)
    finite(state['model_state_dict'])
    finite(state['optimizer_state_dict'])
    best_state = torch.load(best, map_location='cpu', weights_only=False)
    finite(best_state)
    assert best_state.keys() == state['matched_best_model'].keys()
    assert all(torch.equal(value, state['matched_best_model'][key]) for key, value in best_state.items())
    rows = [json.loads(line) for line in (args.out / 'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in rows] == list(range(1, 981))
    assert all(math.isfinite(r['loss']) for r in rows)
    receipt = {'config_sha256': sha(args.config), 'source_sha256': state_receipt['source_sha256'], 'best_model_sha256': sha(best), 'full_state_sha256': sha(state_path), 'terminal_epoch': 980, 'selection_state': {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in selector.items()}, 'unused_native_fields_serialized_as_null': ['best_raw_mr', 'best_cal_mr'], 'validation_evaluations': 49, 'TEST_access': False, 'inference_still_required': True, 'receipt_recovery_only': True, 'recovery_source_sha256': sha(Path(__file__)), 'training_rerun': False}
    target = args.out / 'COMPLETE.json'
    assert not target.exists()
    temporary = args.out / 'COMPLETE.recovery.tmp'
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
