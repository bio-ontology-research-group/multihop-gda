"""Read-only checkpoint geometry, full-pool ranking and gradient diagnostics."""
import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from compositional_gda.common import atomic_savez, canonical_sha, installed_versions, read_json, sha, write_json
from compositional_gda.fit_diagnostics import filtered_ranks, score_matrix, summarize
from compositional_gda.models import build_model

STRUCTURES = ('1p_inverse_associated_with', '2p_inverse')


def gradient_probe(model, arrays, name, device, config):
    """Measure separate loss gradients on a retained deterministic batch."""
    rng = np.random.default_rng(117)
    tensor = lambda value: torch.as_tensor(value, device=device)
    batches = {}
    weight_sum = 0.0
    for structure in STRUCTURES:
        rows = rng.choice(len(arrays[structure + '_anchors']), config['batch_size'] // 2, replace=False)
        candidates = arrays[structure + '_candidates']
        negatives, weights = [], []
        for row in rows:
            offsets = arrays[structure + '_answer_offsets']
            answers = candidates[arrays[structure + '_answer_columns'][offsets[row]:offsets[row + 1]]]
            negatives.append(rng.choice(candidates[~np.isin(candidates, answers)], config['negative_sample_size'], replace=True))
            weights.append((4 + len(answers)) ** -0.5)
        weights = tensor(np.asarray(weights, dtype=np.float32))
        weight_sum = weight_sum + weights.sum()
        batches[structure] = (rows, np.asarray(negatives), weights)
    all_terms = {}
    for structure, (rows, negatives, weights) in batches.items():
        anchors = tensor(arrays[structure + '_anchors'][rows])
        relations = tensor(np.broadcast_to(arrays[structure + '_path'], (len(rows), len(arrays[structure + '_path']))).copy())
        positives = tensor(arrays[structure + '_positives'][rows, None])
        query = model.encode(anchors, relations)
        positive = model.score(query, positives).squeeze(1)
        negative = model.score(query, tensor(negatives), negative=True)
        all_terms[structure + ':positive'] = -(F.logsigmoid(positive) * weights).sum() / weight_sum / 2
        all_terms[structure + ':negative'] = -(F.logsigmoid(-negative).mean(1) * weights).sum() / weight_sum / 2
    terms = {'positive': all_terms[name + ':positive'], 'negative': all_terms[name + ':negative'],
             'joint_query': sum(all_terms.values()), 'membership': model.auxiliary_losses()['membership']}
    parameters = list(model.named_parameters())
    gradients = {key: torch.autograd.grad(value, [p for _, p in parameters], retain_graph=True, allow_unused=True)
                 for key, value in terms.items()}
    result = {'losses': {key: float(value.detach()) for key, value in terms.items()}, 'parameters': {}}
    for index, (parameter_name, parameter) in enumerate(parameters):
        gs = {key: grads[index] for key, grads in gradients.items()}
        norms = {key: float(g.double().norm()) if g is not None else 0.0 for key, g in gs.items()}
        dots = {}
        for first, second in [('positive', 'negative'), ('positive', 'membership'), ('negative', 'membership'), ('joint_query', 'membership')]:
            if gs[first] is not None and gs[second] is not None:
                dot = float((gs[first].double() * gs[second].double()).sum())
                denominator = norms[first] * norms[second]
                dots[first + ':' + second] = {'dot': dot, 'cosine': dot / denominator if denominator else None}
            else:
                dots[first + ':' + second] = {'dot': 0.0, 'cosine': None}
        result['parameters'][parameter_name] = {'norms': norms, 'pairs': dots, 'parameter_norm': float(parameter.detach().double().norm())}
    result['mixed_objective'] = {'contributions': {key: float(value.detach()) for key, value in all_terms.items()}, 'query_sum': float(terms['joint_query'].detach()), 'membership_once': float(terms['membership'].detach()), 'total': float((terms['joint_query'] + terms['membership']).detach()), 'joint_weight_sum': float(weight_sum)}
    result['batch'] = {structure: {'rows': rows.tolist(), 'negative_ids': negatives.tolist(), 'weights': weights.detach().cpu().tolist()} for structure, (rows, negatives, weights) in batches.items()}
    return result


def inspect(model, arrays, name, archived, config, device):
    """Recompute every gene score and quantify fixed-target competitors."""
    candidates = arrays[name + '_candidates']
    matrix = score_matrix(model, arrays[name + '_anchors'], arrays[name + '_path'], candidates, device,
                          config['query_chunk'], config['score_chunk_elements'], config['dim'])
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite scores')
    if not np.allclose(matrix, archived[name + '_scores'], rtol=1e-5, atol=1e-5):
        raise ValueError('Recomputed scores differ from archived scores')
    columns = arrays[name + '_positive_columns']
    ranks, pool = filtered_ranks(matrix, columns, arrays[name + '_answer_offsets'], arrays[name + '_answer_columns'])
    if not np.array_equal(ranks, archived[name + '_ranks']):
        raise ValueError('Recomputed ranks differ from archived ranks')
    independent = []
    records = {'target_score': matrix[np.arange(len(matrix)), columns], 'ranks': ranks}
    competitor = matrix.copy()
    for row in range(len(matrix)):
        offsets = arrays[name + '_answer_offsets']
        known = arrays[name + '_answer_columns'][offsets[row]:offsets[row + 1]]
        competitor[row, known] = -np.inf
        target = matrix[row, columns[row]]
        independent.append(1 + np.sum(competitor[row] > target) + 0.5 * np.sum(competitor[row] == target))
    if not np.array_equal(ranks, np.asarray(independent)):
        raise ValueError('Independent ranks differ')
    records.update(negative_max=competitor.max(1), negative_tenth=np.partition(competitor, -10, axis=1)[:, -10],
                   violating_negatives=(competitor > records['target_score'][:, None]).sum(1))
    tensor = lambda value: torch.as_tensor(value, device=device)
    with torch.no_grad():
        anchors = tensor(arrays[name + '_anchors'])
        path = tensor(np.broadcast_to(arrays[name + '_path'], (len(anchors), len(arrays[name + '_path']))).copy())
        center, offset = model.encode(anchors, path)
        points = model.answer_points(tensor(arrays[name + '_positives']))
        delta = (points - center).abs()
        outside = torch.relu(delta - offset).sum(1)
        inside = torch.minimum(delta, offset).sum(1)
        training_score = model.score((center, offset), tensor(arrays[name + '_positives'][:, None])).squeeze(1)
        records.update(positive_outside=outside.cpu().numpy(), positive_inside=inside.cpu().numpy(),
                       positive_training_score=training_score.cpu().numpy(), query_offset_mean=offset.mean(1).cpu().numpy())
        center_coeff = model.center_mul(path[0]).prod(0)
        offset_coeff = model.offset_mul(path[0]).prod(0).abs()
        records.update(center_coefficient=center_coeff.cpu().numpy(), offset_derivative_abs=offset_coeff.cpu().numpy())
        geometry = {'center_coefficient_abs_mean': float(center_coeff.abs().mean()), 'center_coefficient_abs_max': float(center_coeff.abs().max()),
                    'offset_derivative_abs_mean': float(offset_coeff.mean()), 'encoded_center_rms_sd': float(center.std(0, unbiased=False).square().mean().sqrt()),
                    'encoded_offset_mean': float(offset.mean()), 'training_ranking_score_max_abs_difference': float(np.max(np.abs(records['positive_training_score'] - records['target_score'])))}
    summary = {'metrics': summarize(ranks, pool), 'geometry': geometry, 'full_pool_mean_violations': float(records['violating_negatives'].mean()),
               'positive_margin_to_max_mean': float((records['target_score'] - records['negative_max']).mean()),
               'positive_margin_to_tenth_mean': float((records['target_score'] - records['negative_tenth']).mean()),
               'archive_score_max_abs_difference': float(np.max(np.abs(matrix - archived[name + '_scores']))),
               'gradients': gradient_probe(model, arrays, name, device, config)}
    return records, summary, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output already exists')
    args.output.mkdir(parents=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    provenance = {'probe_sha256': sha(__file__), 'model_sha256': sha(Path(__file__).with_name('models.py')), 'versions': installed_versions(), 'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu', 'numerics': {'deterministic_algorithms': True, 'allow_tf32': False, 'cublas_workspace_config': ':4096:8'}, 'runs': {}, 'support_source': {name: sha(Path(__file__).with_name(name)) for name in ['common.py', 'fit_diagnostics.py', 'data.py', '__init__.py']}}
    summaries = []
    runs = sorted(args.campaign.glob('*geometre*candidate_genes*'))
    if len(runs) != 2:
        raise ValueError('Expected exactly two sign arms')
    signs = [read_json(run / 'identity.json')['model']['membership_mode'] for run in runs]
    if set(signs) != {'original', 'sign_corrected'}:
        raise ValueError('Expected distinct original and corrected signs')
    for run in runs:
        identity = read_json(run / 'identity.json')
        complete = read_json(run / 'COMPLETE.json')
        if canonical_sha(identity) != complete['identity_sha256'] or sha(run / 'identity.json') != complete['files']['identity.json']:
            raise ValueError('Run identity digest differs')
        if identity['source']['models.py'] != provenance['model_sha256']:
            raise ValueError('Model source changed')
        if identity['debug']['negative_pool'] != 'candidate_genes' or identity['debug'].get('positive_sampling', 'fixed') != 'fixed' or identity['model']['dim'] != 100 or identity['model']['gamma'] != 20:
            raise ValueError('Frozen configuration differs')
        arrays = dict(np.load(run / 'sample.npz'))
        for structure in STRUCTURES:
            candidates = arrays[structure + '_candidates']
            if len(candidates) != 13625 or len(arrays[structure + '_anchors']) != 256 or not np.array_equal(candidates[arrays[structure + '_positive_columns']], arrays[structure + '_positives']):
                raise ValueError('Frozen sample differs')
        if not np.array_equal(arrays[STRUCTURES[0] + '_candidates'], arrays[STRUCTURES[1] + '_candidates']):
            raise ValueError('Candidate pools differ')
        if sha(run / 'sample.npz') != complete['files']['sample.npz']:
            raise ValueError('Sample digest differs')
        digests = {}
        for step in [0, 250, 1000, 2000]:
            checkpoint = f'checkpoints/step-{step:06d}.pt'
            archive = f'fit/step-{step:06d}-scores.npz'
            for name in [checkpoint, archive]:
                digests[name] = sha(run / name)
                if digests[name] != complete['files'][name]:
                    raise ValueError('Archive digest differs')
            state = torch.load(run / checkpoint, map_location='cpu', weights_only=True)
            if state['config'] != identity['model'] or state['identity_sha256'] != complete['identity_sha256'] or state['step'] != step:
                raise ValueError('Checkpoint identity differs')
            model = build_model(state['config'], state['model']['center_embedding.weight'].shape[0], state['model']['center_mul.weight'].shape[0]).to(device)
            model.load_state_dict(state['model'])
            model.eval()
            archived = dict(np.load(run / archive))
            for structure in STRUCTURES:
                raw, summary, matrix = inspect(model, arrays, structure, archived, state['config'], device)
                stem = f'{identity["model"]["membership_mode"]}-{step:06d}-{structure}'
                atomic_savez(args.output / (stem + '.npz'), scores=matrix, **raw)
                entry = {'run': run.name, 'step': step, 'structure': structure, **summary}
                summaries.append(entry)
                write_json(args.output / 'results.json', summaries)
                print(json.dumps({key: entry[key] for key in ['run', 'step', 'structure', 'metrics', 'geometry']}), flush=True)
            del model
        provenance['runs'][run.name] = {'identity_file_sha256': sha(run / 'identity.json'), 'canonical_identity_sha256': canonical_sha(identity), 'artifacts': digests}
    write_json(args.output / 'provenance.json', provenance)
    write_json(args.output / 'COMPLETE.json', {'files': {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}})


if __name__ == '__main__':
    main()
