"""One hard-capped GPU0 cost and finite-behavior measurement for four planned arms."""
import argparse
import gc
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, sha, write_json
from compositional_gda.axiom_pilot import Sampler
from compositional_gda.materialization_core import load_bank, initialize, update, auxiliary_scores, bma_scores


def main(bank_dir, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    try:
        bank, pools = load_bank(bank_dir)
        if not torch.cuda.is_available():
            raise RuntimeError('Authorized CUDA device unavailable')
        cases = []
        for model_name in ('geometre', 'betae'):
            for mode in ('direct', 'path'):
                if time.monotonic() - started >= 70:
                    raise TimeoutError('Insufficient remaining measurement budget')
                model, optimizer = initialize(bank, model_name)
                sampler = Sampler(bank, pools)
                torch.cuda.reset_peak_memory_stats()
                label = model_name + '-' + mode
                initial = {name: hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                           for name, tensor in model.state_dict().items()}
                records = []
                for step in range(20):
                    if time.monotonic() - started >= 80:
                        raise TimeoutError('Measurement update budget exhausted')
                    record, audit = update(model, optimizer, sampler, bank, mode)
                    records.append(record)
                arrays, costs = {}, {}
                for direction in ('forward', 'inverse'):
                    if time.monotonic() - started >= 105:
                        raise TimeoutError('Measurement evaluation budget exhausted')
                    before = time.monotonic()
                    arrays['aux_' + direction] = auxiliary_scores(model, bank, mode, direction, rows=2)
                    costs['aux_' + direction] = {'seconds': time.monotonic() - before,
                                                 'shape': list(arrays['aux_' + direction].shape), 'total_pilot_rows': 16}
                    profiles = bank['clinical']['train']['profiles']
                    selected = sorted(profiles, key=len)
                    profiles = [selected[0], selected[-1]]
                    before = time.monotonic()
                    arrays['bma_' + direction] = bma_scores(model, bank, profiles, direction)
                    costs['bma_' + direction] = {'seconds': time.monotonic() - before,
                                                 'shape': list(arrays['bma_' + direction].shape),
                                                 'TRAIN_arities': [len(p) for p in profiles],
                                                 'full_TRAIN_arities': [len(p) for p in selected],
                                                 'validation_arities': [len(p) for p in bank['clinical']['validation']['profiles']],
                                                 'scope': 'TRAIN-only measurement; validation cardinalities only, no validation neural scoring'}
                if any(not np.isfinite(array).all() for array in arrays.values()):
                    raise FloatingPointError('Nonfinite measurement scores')
                atomic_savez(output / (label + '-scores.npz'), **arrays)
                before = time.monotonic()
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'rng': {name: value.bit_generator.state for name, value in sampler.rng.items()},
                            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                            'numpy_global_rng': np.random.get_state(), 'python_rng': random.getstate()},
                           output / (label + '-state.pt'))
                checkpoint_seconds = time.monotonic() - before
                cases.append({'model': model_name, 'mode': mode, 'updates': len(records), 'initial_tensor_digests': initial,
                              'update_records': records, 'update_median_seconds': float(np.median([r['seconds'] for r in records[3:]])),
                              'update_p95_seconds': float(np.percentile([r['seconds'] for r in records[3:]], 95)),
                              'evaluation': costs, 'checkpoint_seconds': checkpoint_seconds,
                              'checkpoint_bytes': (output / (label + '-state.pt')).stat().st_size,
                              'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
                write_json(output / 'measurement.json', {'cases': cases, 'elapsed_seconds': time.monotonic() - started})
                del model, optimizer, sampler
                gc.collect()
                torch.cuda.empty_cache()
        write_json(output / 'identity.json', {'bank_complete_sha256': sha(Path(bank_dir) / 'COMPLETE.json'),
                   'source_sha256': sha(__file__), 'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                   'scope': 'Cost/finite-behavior measurement only,20updates perplannedcondition, no success/selection claim',
                   'caps': {'internal_updates': 80, 'internal_evaluation': 105, 'external_seconds': 120}})
        write_json(output / 'COMPLETE.json', {'elapsed_seconds': time.monotonic() - started,
                   'files': {p.name: sha(p) for p in output.iterdir() if p.is_file()}})
    except BaseException as error:
        write_json(output / 'ATTENTION.json', {'error': repr(error), 'elapsed_seconds': time.monotonic() - started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    main(args.bank, args.output)
