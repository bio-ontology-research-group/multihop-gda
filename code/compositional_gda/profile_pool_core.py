"""Balanced clinical episodes with paired singleton and learned-profile scoring."""
from pathlib import Path
import random
import time

import numpy as np
import torch

from compositional_gda.common import read_json, sha
from compositional_gda.axiom_pilot import Sampler
from compositional_gda.models import query_loss
from compositional_gda.profile_pool_model import ProfileGeometrE


class ProfileSampler:
    """Use the same conservative gene contrasts and terminal positives in both arms."""
    base_negative = Sampler.base_negative

    def __init__(self, bank, pools):
        self.bank, self.pools = bank, pools
        self.genes = np.asarray(bank['gene_ids'])
        self.rng = {name: np.random.default_rng(seed) for name, seed in
                    (('base_query', 901), ('base_value', 902), ('singleton', 903), ('aux_value', 904))}
        self.base_exposures = np.zeros(len(bank['base_queries']), dtype=np.int64)
        self.aux_exposures = np.zeros(len(bank['profiles']), dtype=np.int64)
        self.positive_exposures = {str(i): {str(g): 0 for g in row['positive_ids']}
                                   for i, row in enumerate(bank['profiles'])}

    def draw(self):
        base_ids = self.rng['base_query'].integers(len(self.bank['base_queries']), size=96)
        profile_ids = np.tile(np.arange(len(self.bank['profiles']), dtype=np.int64), 2)
        if len(profile_ids) != 32:
            raise ValueError('Reviewed balanced16-profile bank required')
        positive, negative, singleton_hp = [], [], []
        for index in base_ids:
            row = self.bank['base_queries'][int(index)]
            positive.append(row['answers'][int(self.rng['base_value'].integers(len(row['answers'])))])
            negative.append(self.base_negative(row))
        for index in profile_ids:
            row = self.bank['profiles'][int(index)]
            hp = row['profile'][int(self.rng['singleton'].integers(len(row['profile']))) ]
            gene = row['positive_ids'][int(self.rng['aux_value'].integers(len(row['positive_ids']))) ]
            singleton_hp.append(hp)
            positive.append(gene)
            negative.append(self.rng['aux_value'].choice(self.pools['hp_' + str(hp)], size=32, replace=True))
            self.positive_exposures[str(int(index))][str(gene)] += 1
        np.add.at(self.base_exposures, base_ids, 1)
        np.add.at(self.aux_exposures, profile_ids, 1)
        return (base_ids, profile_ids, np.asarray(singleton_hp, dtype=np.int64),
                np.asarray(positive, dtype=np.int64), np.asarray(negative, dtype=np.int64))


def load_bank(directory):
    directory = Path(directory)
    complete = read_json(directory / 'COMPLETE.json')
    for name, digest in complete['files'].items():
        if sha(directory / name) != digest:
            raise ValueError('Profile bank differs: ' + name)
    bank = read_json(directory / 'bank.json')
    if sha(Path(bank['prepared_data']) / 'identity.json') != bank['prepared_identity_sha256']:
        raise ValueError('Original clean parent identity differs')
    for name, digest in bank['prepared_files'].items():
        if sha(Path(bank['prepared_data']) / name) != digest:
            raise ValueError('Original clean parent artifact differs')
    return bank, dict(np.load(directory / 'negative-pools.npz', allow_pickle=False))


def initialize(bank):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(1)
    model = ProfileGeometrE(bank['num_entities'], bank['num_relations'], bank['hp_ids'], bank['inverse_relations']).to('cuda:0')
    return model, torch.optim.Adam(model.parameters(), lr=1e-4)


def gradient_norm(parameters):
    values = [parameter.grad.norm() for parameter in parameters if parameter.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(values))) if values else None


def update(model, optimizer, sampler, bank, mode):
    if mode not in ('pool', 'singleton'):
        raise ValueError('Unreviewed clinical profile condition')
    started = time.monotonic()
    base_ids, profile_ids, singleton_hp, positive, negative = sampler.draw()
    optimizer.zero_grad(set_to_none=True)
    device = model.center_embedding.weight.device
    base = [bank['base_queries'][int(i)] for i in base_ids]
    profiles = [bank['profiles'][int(i)] for i in profile_ids]
    pos = torch.as_tensor(positive, device=device)
    neg = torch.as_tensor(negative, device=device)
    query = model.encode(torch.as_tensor([row['anchor'] for row in base], device=device),
                         torch.as_tensor([[row['relation']] for row in base], device=device))
    base_loss, _, _ = query_loss(model.score(query, pos[:96, None])[:, 0], model.score(query, neg[:96], negative=True),
                                torch.as_tensor([row['weight'] for row in base], device=device))
    if mode == 'pool':
        query = model.encode_profiles([row['profile'] for row in profiles])
    else:
        query = model.encode(torch.as_tensor(singleton_hp, device=device),
                             torch.as_tensor([bank['inverse_relations']], device=device).expand(32, -1))
    aux_loss, _, _ = query_loss(model.score(query, pos[96:, None])[:, 0], model.score(query, neg[96:], negative=True),
                               torch.as_tensor([row['source_cardinality_weight'] for row in profiles], device=device))
    loss = .75 * base_loss + .25 * aux_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite clinical loss')
    loss.backward()
    raw_norm = gradient_norm(model.parameters())
    pool_norm = gradient_norm(model.profile_pool.parameters())
    if raw_norm is None or not np.isfinite(raw_norm) or pool_norm is not None and not np.isfinite(pool_norm):
        raise FloatingPointError('Nonfinite raw gradient norm')
    if mode == 'pool' and pool_norm is None:
        raise RuntimeError('Pool graph detached from the supervised objective')
    relation_norms = []
    for relation in bank['inverse_relations']:
        values = [table.weight.grad[relation].norm() for table in
                  (model.center_mul, model.center_add, model.offset_mul, model.offset_add) if table.weight.grad is not None]
        relation_norms.append(float(torch.linalg.vector_norm(torch.stack(values))))
    optimizer.step()
    torch.cuda.synchronize()
    record = {'seconds': time.monotonic() - started, 'loss': float(loss.detach()),
              'base_weighted_loss': float(.75 * base_loss.detach()), 'aux_weighted_loss': float(.25 * aux_loss.detach()),
              'raw_gradient_norm': raw_norm, 'raw_pool_gradient_norm': pool_norm,
              'raw_first_projection_gradient_norm': relation_norms[0], 'raw_second_projection_gradient_norm': relation_norms[1],
              'base_weight_sum': sum(row['weight'] for row in base),
              'aux_weight_sum': sum(row['source_cardinality_weight'] for row in profiles),
              'valid_auxiliary_HP_occurrences': sum(len(row['profile']) for row in profiles) if mode == 'pool' else 32}
    return record, (base_ids, profile_ids, singleton_hp, positive, negative)


@torch.no_grad()
def pooled_scores(model, bank, profiles, return_geometry=False, pad_to=None):
    query, pooled = model.encode_profiles(profiles, return_pooled=True, pad_to=pad_to)
    device = model.center_embedding.weight.device
    genes = torch.as_tensor(bank['gene_ids'], device=device)
    values = [model.score(query, chunk[None, :].expand(len(profiles), -1)).cpu().numpy() for chunk in genes.split(1024)]
    scores = np.concatenate(values, axis=1)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite pooled score matrix')
    if return_geometry:
        return scores, {'center': query[0].cpu().numpy(), 'width': query[1].cpu().numpy(),
                        'pooled_center': pooled[0].cpu().numpy(), 'pooled_width': pooled[1].cpu().numpy()}
    return scores


@torch.no_grad()
def native_bma_scores(model, bank, profiles):
    device = model.center_embedding.weight.device
    genes = torch.as_tensor(bank['gene_ids'], device=device)
    results = []
    for profile in profiles:
        if not profile:
            raise ValueError('Empty profiles abstain outside BMA scoring')
        anchors = torch.as_tensor(profile, device=device)
        query = model.encode(anchors, torch.as_tensor([bank['inverse_relations']], device=device).expand(len(anchors), -1))
        chunks = []
        for candidates in genes.split(1024):
            values = model.score(query, candidates[None, :].expand(len(anchors), -1))
            chunks.append(((values.max(0).values + values.mean(0)) / 2).cpu().numpy())
        results.append(np.concatenate(chunks))
    values = np.stack(results)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite native BMA scores')
    return values


@torch.no_grad()
def sensitivity(model, bank, profiles):
    real = model.encode_profiles(profiles, return_pooled=True)
    reversed_values = model.encode_profiles([list(reversed(profile)) for profile in profiles], return_pooled=True)
    padded = model.encode_profiles(profiles, pad_to=max(map(len, profiles)) + 7, return_pooled=True)
    output = {}
    for name, alternative in [('reordering', reversed_values), ('padding', padded)]:
        errors = [float((left - right).abs().max()) for group_a, group_b in zip(real, alternative) for left, right in zip(group_a, group_b)]
        passed = all(torch.allclose(left, right, rtol=2e-5, atol=2e-5)
                     for group_a, group_b in zip(real, alternative) for left, right in zip(group_a, group_b))
        output[name] = {'max_absolute_error': max(errors), 'allclose_rtol': 2e-5, 'allclose_atol': 2e-5, 'passed': passed}
        if not passed:
            raise FloatingPointError('Profile operator numerical invariance audit failed: ' + name)
    for name, invalid in [('empty', [[]]), ('non_HP', [[bank['gene_ids'][0]]])]:
        try:
            model.encode_profiles(invalid)
        except ValueError:
            output[name + '_rejected'] = True
        else:
            raise RuntimeError('Profile input guard failed: ' + name)
    first = profiles[0][0]
    pooled = model.encode_profiles([[first]])
    bypass = model.encode(torch.as_tensor([first], device=model.center_embedding.weight.device),
                          torch.as_tensor([bank['inverse_relations']], device=model.center_embedding.weight.device))
    output['k1_pooled_vs_native_max_absolute_difference'] = max(float((a - b).abs().max()) for a, b in zip(pooled, bypass))
    return output
