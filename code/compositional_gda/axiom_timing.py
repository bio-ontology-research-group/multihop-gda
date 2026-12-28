"""Hard-bounded scientific cost measurement, not a training-success experiment."""
import argparse
import json
import math
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.axiom_model import OPERATOR, RecursiveGeometrE
from compositional_gda.axiom_queries import shape
from compositional_gda.models import query_loss


def evaluation_cost(model, bank, inputs, output, started):
    device = model.center_embedding.weight.device
    class_ids = np.asarray(bank['class_ids'])
    positions = {int(value): i for i, value in enumerate(class_ids)}
    examples = {}
    for index, row in enumerate(bank['ontology_queries']):
        if row['pattern'] not in examples or len(row['asserted_ids']) < len(bank['ontology_queries'][examples[row['pattern']]]['asserted_ids']):
            examples[row['pattern']] = index
    arrays, flags, records = [], [], []
    with torch.no_grad():
        for index in examples.values():
            if time.monotonic() - started > 105:
                raise TimeoutError('Insufficient cap remaining for evaluation measurement')
            row = bank['ontology_queries'][index]
            torch.cuda.synchronize()
            before = time.monotonic()
            query = model.encode_queries([row['numeric_ast']])
            chunks = []
            for begin in range(0, len(class_ids), 4096):
                ids = torch.as_tensor(class_ids[begin:begin + 4096], device=device)[None, :]
                chunks.append(model.carrier_score(query, ids)[0].cpu().numpy())
            scores = np.concatenate(chunks)
            encoded_seconds = time.monotonic() - before
            before = time.monotonic()
            eligible = np.ones(len(scores), dtype=bool)
            eligible[[positions[int(value)] for value in row['licensed_ids']]] = False
            ordered = np.sort(scores[eligible])
            values = scores[[positions[int(value)] for value in row['asserted_ids']]]
            left = np.searchsorted(ordered, values, side='left')
            right = np.searchsorted(ordered, values, side='right')
            ranks = 1 + len(ordered) - right + .5 * (right - left)
            records.append({'query_index': index, 'pattern': row['pattern'], 'candidates': len(class_ids),
                            'positive_count': len(values), 'score_seconds': encoded_seconds,
                            'sort_rank_seconds': time.monotonic() - before,
                            'carrier_ranks_for_cost_only': ranks.tolist()})
            arrays.append(scores)
            flags.append(bool(query['empty'][0]))
        genes = torch.as_tensor(bank['gene_ids'], device=device)
        bma, bma_records = {}, []
        for direction in ('forward', 'inverse'):
            results = []
            for profile in inputs['profiles']:
                if time.monotonic() - started > 105:
                    raise TimeoutError('Insufficient cap remaining for BMA measurement')
                anchors = torch.as_tensor(profile['anchors'], device=device)
                path = torch.as_tensor(inputs[direction + '_relations'], device=device)
                before = time.monotonic()
                chunks = []
                if direction == 'inverse':
                    query = model.encode(anchors, path[None, :].expand(len(anchors), -1))
                    for ids in genes.split(2048):
                        scores = model.score(query, ids[None, :].expand(len(anchors), -1))
                        chunks.append(((scores.max(0).values + scores.mean(0)) / 2).cpu().numpy())
                else:
                    for ids in genes.split(2048):
                        query = model.encode(ids, path[None, :].expand(len(ids), -1))
                        scores = model.score(query, anchors[None, :].expand(len(ids), -1))
                        chunks.append(((scores.max(1).values + scores.mean(1)) / 2).cpu().numpy())
                results.append(np.concatenate(chunks))
                bma_records.append({'direction': direction, 'TRAIN_disease': profile['TRAIN_disease'],
                                    'arity': len(anchors), 'candidates': len(genes),
                                    'seconds': time.monotonic() - before})
            bma[direction] = np.stack(results)
    before = time.monotonic()
    synthetic = np.tile(bma['inverse'], (8, 1)).astype(np.float64)
    n = len(synthetic) - 1
    total, squares = synthetic.sum(0), (synthetic * synthetic).sum(0)
    mean = (total[None, :] - synthetic) / n
    variance = np.maximum(squares[None, :] / n - synthetic * synthetic / n - mean * mean, 0)
    calibrated = (synthetic - mean) / np.maximum(np.sqrt(variance), 1e-6)
    np.argsort(calibrated, axis=1)
    cpu_cal_rank_seconds = time.monotonic() - before
    atomic_savez(output / 'evaluation-cost-scores.npz', class_carrier=np.stack(arrays), class_empty=np.asarray(flags),
                 class_query_indices=np.asarray(list(examples.values())), forward_bma=bma['forward'], inverse_bma=bma['inverse'])
    return {'class_blocks': records, 'BMA_blocks': bma_records,
            'synthetic32row_calibration_sort_seconds': cpu_cal_rank_seconds,
            'target_panel_profile_lengths': inputs['target_panel_profile_lengths'],
            'scope': 'TRAIN profile score timing; synthetic32row calibration cost only, no heldout neural forwards or success inference'}


def run(directory, evaluation_inputs, output, maximum_updates=100, internal_seconds=80):
    started = time.monotonic()
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(output)
    complete = read_json(directory / 'COMPLETE.json')
    if sha(directory / 'bank.json') != complete['files']['bank.json']:
        raise ValueError('Timing bank changed')
    bank = read_json(directory / 'bank.json')
    for name, digest in bank['source_hashes'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Timing bank source changed: ' + name)
    evaluation = read_json(evaluation_inputs)
    if evaluation['source_sha256'] != sha(Path(__file__).with_name('axiom_eval_inputs.py')):
        raise ValueError('Evaluation input producer changed')
    if evaluation['prepared_identity_sha256'] != bank['prepared_identity_sha256']:
        raise ValueError('Evaluation prepared source differs')
    if evaluation['bank_complete_sha256'] != sha(directory / 'COMPLETE.json'):
        raise ValueError('Evaluation cost inputs differ from the timing bank')
    if not 0 < maximum_updates <= 100 or not 0 < internal_seconds <= 80:
        raise ValueError('Reviewed timing caps exceeded')
    if not torch.cuda.is_available():
        raise RuntimeError('Timing requires the authorized workstation CUDA device')
    output.mkdir(parents=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device('cuda:0')
    model = RecursiveGeometrE(bank['num_entities'], bank['num_relations'], 100, 20,
                             alpha=.2, answer_embedding=False, membership_mode='disabled').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    rng = {name: np.random.default_rng(seed) for name, seed in
           (('base_query', 901), ('base_value', 902), ('aux_query', 903), ('aux_value', 904))}
    sources = {name: sha(Path(__file__).with_name(name)) for name in
               ('axiom_timing.py', 'axiom_eval_inputs.py', 'axiom_model.py', 'axiom_queries.py', 'models.py')}
    identity = {'format': 'bounded-operator-timing-v1', 'bank_complete_sha256': sha(directory / 'COMPLETE.json'),
                'bank_path': str(directory.resolve()), 'operator': OPERATOR, 'source_hashes': sources,
                'evaluation_input_sha256': sha(evaluation_inputs),
                'maximum_updates': maximum_updates, 'internal_seconds': internal_seconds,
                'external_hard_cap_seconds': 120, 'seed': 0, 'dim': 100, 'gamma': 20, 'alpha': .2,
                'optimizer': 'Adam1e-4,no clipping,no scheduler', 'base_slots': 96, 'aux_slots': 32,
                'negative_count': 32, 'group_fractions': {'base': .75, 'aux': .25},
                'query_sampling': 'with replacement, independent four RNG streams; cost measurement only',
                'baseline_pool': 'original prepared entity count; gene-only inverse GDA',
                'auxiliary_pool': 'declared ontology class IDs, reject full licensed masks',
                'not_scientific_pilot': True, 'torch': torch.__version__,
                'GPU': torch.cuda.get_device_name(0)}
    write_json(output / 'identity.json', identity)
    torch.save({'identity_sha256': canonical_sha(identity), 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'rng': {name: value.bit_generator.state for name, value in rng.items()},
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'python_rng': random.getstate(), 'numpy_global_rng': np.random.get_state(), 'step': 0}, output / 'initial.pt')
    stopping = [False]
    def stop(signum, frame):
        stopping[0] = True
    for value in (signal.SIGTERM, signal.SIGINT):
        signal.signal(value, stop)
    classes = np.asarray(bank['class_ids'], dtype=np.int64)
    genes = np.asarray(bank['gene_ids'], dtype=np.int64)
    rows = bank['ontology_queries']
    complex_rows = [i for i, row in enumerate(rows) if row['pattern'] not in ('Anchor', 'P(Anchor)')]
    if not complex_rows:
        raise ValueError('No complex cost-measurement queries')
    removal_counts = {rule: 0 for rule in ('recorded', 'named_closure', 'reflexivity', 'I_elimination', 'I_introduction', 'filler_monotonicity')}
    sampled_removals = {}
    def negative(generator, known, pool, audit_row=None):
        values = []
        count = 0
        for attempt in range(10000):
            drawn = (generator.integers(pool, size=64) if isinstance(pool, int)
                     else generator.choice(pool, size=64, replace=True))
            rejected = drawn[np.isin(drawn, known)]
            if audit_row is not None:
                counts = sampled_removals.setdefault(audit_row['pattern'], {rule: 0 for rule in removal_counts})
                rules = {'recorded': audit_row['asserted_ids'], **audit_row['licensed_rule_ids']}
                for rule in removal_counts:
                    matched = np.isin(rejected, rules[rule])
                    counts[rule] += int(matched.sum())
                    rejected = rejected[~matched]
                if len(rejected):
                    raise ValueError('Licensed filter rejection lacks recorded rule lineage')
            accepted = drawn[~np.isin(drawn, known)]
            values.append(accepted)
            count += len(accepted)
            if count >= 32:
                return np.concatenate(values)[:32]
        raise ValueError('No eligible contrasts within bounded draw attempts')
    records = []
    for step in range(maximum_updates):
        if stopping[0] or time.monotonic() - started >= internal_seconds:
            break
        torch.cuda.synchronize()
        before = time.monotonic()
        base_ids = rng['base_query'].integers(len(bank['base_queries']), size=96)
        base = [bank['base_queries'][int(i)] for i in base_ids]
        base_positive = [row['answers'][int(rng['base_value'].integers(len(row['answers'])))] for row in base]
        base_negative = [negative(rng['base_value'], np.asarray(row['answers']),
                                 genes if row['negative_pool'] == 'gene' else bank['original_graph_entity_count']) for row in base]
        aux_ids = rng['aux_query'].choice(complex_rows, size=32, replace=True)
        selected = [rows[int(i)] for i in aux_ids]
        positive = [row['asserted_ids'][int(rng['aux_value'].integers(len(row['asserted_ids'])))] for row in selected]
        negatives = [negative(rng['aux_value'], np.asarray(row['licensed_ids']), classes, row) for row in selected]
        for row in selected:
            removal_counts['recorded'] += len(row['asserted_ids'])
            for rule, values in row['licensed_rule_ids'].items():
                removal_counts[rule] += len(values)
        optimizer.zero_grad(set_to_none=True)
        anchors = torch.as_tensor([row['anchor'] for row in base], device=device)
        relations = torch.as_tensor([[row['relation']] for row in base], device=device)
        encoded = model.encode(anchors, relations)
        base_pos = model.score(encoded, torch.as_tensor(base_positive, device=device)[:, None])[:, 0]
        base_neg = model.score(encoded, torch.as_tensor(np.asarray(base_negative), device=device), negative=True)
        base_weights = torch.as_tensor([row['weight'] for row in base], device=device)
        base_loss, _, _ = query_loss(base_pos, base_neg, base_weights)
        groups = {}
        for index, row in enumerate(selected):
            groups.setdefault(shape(row['numeric_ast']), []).append(index)
        pos_parts, neg_parts, weight_parts, gap_parts = [], [], [], []
        empty_count = 0
        for positions in groups.values():
            query = model.encode_queries([selected[i]['numeric_ast'] for i in positions])
            pos_parts.append(model.carrier_score(query, torch.as_tensor([positive[i] for i in positions], device=device)[:, None])[:, 0])
            neg_parts.append(model.carrier_score(query, torch.as_tensor(np.asarray([negatives[i] for i in positions]), device=device), negative=True))
            weight_parts.append(torch.as_tensor([math.sqrt(1 / (4 + len(selected[i]['asserted_ids']))) for i in positions], device=device))
            gap_parts.append(query['gap'])
            empty_count += int(query['empty'].sum())
        aux_loss, _, _ = query_loss(torch.cat(pos_parts), torch.cat(neg_parts), torch.cat(weight_parts))
        gap = torch.cat(gap_parts).mean()
        loss = .75 * base_loss + .25 * (aux_loss + gap)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite cost-measurement loss')
        loss.backward()
        gradient_norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError('Nonfinite cost-measurement gradient')
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - before
        record = {'step': step + 1, 'seconds': elapsed, 'loss': float(loss.detach()),
                  'base_weighted_loss': .75 * float(base_loss.detach()),
                  'aux_weighted_logistic_loss': .25 * float(aux_loss.detach()),
                  'weighted_gap_loss': .25 * float(gap.detach()),
                  'gap_logistic_ratio': float(gap.detach()) / max(float(aux_loss.detach()), 1e-30),
                  'raw_gradient_norm': float(gradient_norm), 'empty_auxiliary_queries': empty_count,
                  'base_query_ids': base_ids.tolist(), 'aux_query_ids': aux_ids.tolist()}
        records.append(record)
        with (output / 'timing.jsonl').open('a') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps({'step': step + 1, 'seconds': elapsed, 'loss': record['loss']}), flush=True)
    measured_evaluation = evaluation_cost(model, bank, evaluation, output, started)
    torch.save({'identity_sha256': canonical_sha(identity), 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'rng': {name: value.bit_generator.state for name, value in rng.items()},
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'python_rng': random.getstate(), 'numpy_global_rng': np.random.get_state(), 'step': len(records)}, output / 'final.pt')
    steady = [row['seconds'] for row in records[10:]]
    result = {'status': 'measured', 'updates': len(records), 'process_seconds_before_marker': time.monotonic() - started,
              'steady_step_seconds_median': float(np.median(steady)) if steady else None,
              'steady_step_seconds_p95': float(np.quantile(steady, .95)) if steady else None,
              'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
              'mask_size_exposures_by_rule': removal_counts,
              'sampled_contrasts_rejected_by_pattern_rule': sampled_removals,
              'evaluation_cost': measured_evaluation,
              'scope': 'Cost measurement only; no success claim, clinical tuning, or numerical-equivalence proof',
              'stop_reason': 'update_cap' if len(records) == maximum_updates else 'time_or_signal_cap'}
    write_json(output / 'measurement.json', result)
    write_json(output / 'COMPLETE.json', {'identity_sha256': canonical_sha(identity),
               'files': {name: sha(output / name) for name in ('identity.json', 'initial.pt', 'final.pt', 'timing.jsonl', 'measurement.json', 'evaluation-cost-scores.npz')}})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--evaluation-inputs', required=True)
    parser.add_argument('--maximum-updates', type=int, default=100)
    parser.add_argument('--internal-seconds', type=int, default=80)
    args = parser.parse_args()
    run(args.bank, args.evaluation_inputs, args.output, args.maximum_updates, args.internal_seconds)
