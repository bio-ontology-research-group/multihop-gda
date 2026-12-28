"""One capped cost and differentiability measurement for learned clinical set pooling."""
import argparse
import gc
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch

from compositional_gda.common import atomic_savez, sha, write_json
from compositional_gda.profile_pool_core import ProfileSampler, load_bank, initialize, update, pooled_scores, native_bma_scores, sensitivity


def main(bank_dir, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    try:
        bank, pools = load_bank(bank_dir)
        if not torch.cuda.is_available():
            raise RuntimeError('Authorized physicalGPU0 unavailable')
        profiles = [row['profile'] for row in bank['profiles']]
        cases = []
        for mode in ('singleton', 'pool'):
            if time.monotonic() - started >= 70:
                raise TimeoutError('Insufficient remaining timing budget')
            model, optimizer = initialize(bank)
            sampler = ProfileSampler(bank, pools)
            torch.cuda.reset_peak_memory_stats()
            initial = {name: hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                       for name, tensor in model.state_dict().items()}
            initial_sensitivity = sensitivity(model, bank, profiles)
            records = []
            for step in range(20):
                if time.monotonic() - started >= 80:
                    raise TimeoutError('Update measurement cap reached')
                row, audit = update(model, optimizer, sampler, bank, mode)
                records.append(row)
            if time.monotonic() - started >= 105:
                raise TimeoutError('Evaluation measurement cap reached')
            arrays, costs = {}, {}
            before = time.monotonic()
            padding = max(len(profile) for profile in bank['validation']['profiles'])
            arrays['pooled'] = pooled_scores(model, bank, profiles * 3, pad_to=max(padding, max(map(len, profiles))))
            costs['pooled'] = {'seconds': time.monotonic() - before, 'shape': list(arrays['pooled'].shape),
                               'padded_width': max(padding, max(map(len, profiles))),
                               'scope': '48 repeated actual TRAIN profiles padded to fixed validation maxarity; no validation neural forward'}
            selected = sorted(profiles, key=len)
            before = time.monotonic()
            arrays['native_bma'] = native_bma_scores(model, bank, [selected[0], selected[-1]])
            costs['native_bma'] = {'seconds': time.monotonic() - before, 'shape': list(arrays['native_bma'].shape),
                                  'TRAIN_arities': [len(selected[0]), len(selected[-1])],
                                  'full_TRAIN_arities': [len(p) for p in profiles],
                                  'validation_arities': [len(p) for p in bank['validation']['profiles']]}
            final_sensitivity = sensitivity(model, bank, profiles)
            atomic_savez(output / (mode + '-scores.npz'), **arrays)
            before = time.monotonic()
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'rng': {name: value.bit_generator.state for name, value in sampler.rng.items()},
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                        'numpy_global_rng': np.random.get_state(), 'python_rng': random.getstate()}, output / (mode + '-state.pt'))
            cases.append({'mode': mode, 'updates': len(records), 'initial_tensor_digests': initial,
                          'initial_sensitivity': initial_sensitivity, 'final_sensitivity': final_sensitivity,
                          'update_records': records, 'update_median_seconds': float(np.median([r['seconds'] for r in records[3:]])),
                          'update_p95_seconds': float(np.percentile([r['seconds'] for r in records[3:]], 95)),
                          'evaluation': costs, 'checkpoint_seconds': time.monotonic() - before,
                          'checkpoint_bytes': (output / (mode + '-state.pt')).stat().st_size,
                          'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
            write_json(output / 'measurement.json', {'cases': cases, 'elapsed_seconds': time.monotonic() - started})
            del model, optimizer, sampler
            gc.collect()
            torch.cuda.empty_cache()
        write_json(output / 'identity.json', {'bank_complete_sha256': sha(Path(bank_dir) / 'COMPLETE.json'),
                   'source_sha256': sha(__file__), 'GPU': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                   'scope': '20updates perplannedcondition, cost/finitebehavior only, no success or trainingbudget selection from outcomes',
                   'gradient_scope': 'raw total/projection norms joint base+aux; pool gradients auxiliary only; not Adam updates',
                   'caps': {'update_seconds': 80, 'evaluation_seconds': 105, 'external_seconds': 120}})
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
