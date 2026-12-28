"""Matched finite-graph endpoint supervision and unchanged path-BMA readouts."""
from pathlib import Path
import random
import time

import numpy as np
import torch

from compositional_gda.common import read_json, sha
from compositional_gda.models import BetaPath, GeometrEPath, query_loss
from compositional_gda.axiom_pilot import Sampler


def load_bank(directory):
    directory = Path(directory)
    complete = read_json(directory / 'COMPLETE.json')
    for name, digest in complete['files'].items():
        if sha(directory / name) != digest:
            raise ValueError('Frozen materialization bank differs: ' + name)
    bank = read_json(directory / 'bank.json')
    if sha(Path(bank['prepared_data']) / 'identity.json') != bank['prepared_identity_sha256']:
        raise ValueError('Original clean parent identity differs')
    for name, digest in bank['prepared_files'].items():
        if sha(Path(bank['prepared_data']) / name) != digest:
            raise ValueError('Original clean parent file differs')
    return bank, dict(np.load(directory / 'negative-pools.npz', allow_pickle=False))


def initialize(bank, model_name):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(1)
    if model_name == 'geometre':
        model = GeometrEPath(bank['num_entities'], bank['num_relations'], 100, 20, alpha=.2,
                             answer_embedding=False, membership_mode='disabled')
    elif model_name == 'betae':
        model = BetaPath(bank['num_entities'], bank['num_relations'], 100, 60, beta_hidden=1600, beta_layers=2)
    else:
        raise ValueError('Unreviewed model')
    model = model.to('cuda:0')
    return model, torch.optim.Adam(model.parameters(), lr=1e-4)


def update(model, optimizer, sampler, bank, mode):
    if mode not in ('direct', 'path'):
        raise ValueError('Unknown materialization condition')
    started = time.monotonic()
    base_ids, aux_ids, positive, negative = sampler.draw()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    base = [bank['base_queries'][int(i)] for i in base_ids]
    auxiliary = [bank['pairs'][int(i)] for i in aux_ids]
    positive = torch.as_tensor(positive, device=device)
    negative = torch.as_tensor(negative, device=device)
    query = model.encode(torch.as_tensor([row['anchor'] for row in base], device=device),
                         torch.as_tensor([[row['relation']] for row in base], device=device))
    base_loss, _, _ = query_loss(model.score(query, positive[:96, None])[:, 0],
                                model.score(query, negative[:96], negative=True),
                                torch.as_tensor([row['weight'] for row in base], device=device))
    query = model.encode(torch.as_tensor([row['anchor'] for row in auxiliary], device=device),
                         torch.as_tensor([row[mode + '_relations'] for row in auxiliary], device=device))
    aux_loss, _, _ = query_loss(model.score(query, positive[96:, None])[:, 0],
                               model.score(query, negative[96:], negative=True),
                               torch.as_tensor([row['source_cardinality_weight'] for row in auxiliary], device=device))
    loss = .75 * base_loss + .25 * aux_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    loss.backward()
    norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite raw gradient norm')
    optimizer.step()
    torch.cuda.synchronize()
    receipt = {'seconds': time.monotonic() - started, 'loss': float(loss.detach()),
               'base_weighted_loss': float(.75 * base_loss.detach()), 'aux_weighted_loss': float(.25 * aux_loss.detach()),
               'raw_gradient_norm': float(norm),
               'base_weight_sum': sum(row['weight'] for row in base),
               'aux_weight_sum': sum(row['source_cardinality_weight'] for row in auxiliary)}
    return receipt, (base_ids, aux_ids, positive.cpu().numpy(), negative.cpu().numpy())


@torch.no_grad()
def auxiliary_scores(model, bank, mode, direction, rows=None):
    device = next(model.parameters()).device
    selected = [row for row in bank['pairs'] if row['direction'] == direction]
    if rows is not None:
        selected = selected[:rows]
    ids = torch.as_tensor(bank['hp_ids'] if direction == 'forward' else bank['gene_ids'], device=device)
    query = model.encode(torch.as_tensor([row['anchor'] for row in selected], device=device),
                         torch.as_tensor([row[mode + '_relations'] for row in selected], device=device))
    result = []
    for candidates in ids.split(512):
        result.append(model.score(query, candidates[None, :].expand(len(selected), -1)).cpu().numpy())
    return np.concatenate(result, axis=1)


@torch.no_grad()
def bma_scores(model, bank, profiles, direction, readout='path'):
    device = next(model.parameters()).device
    if readout == 'path':
        relations = bank['clinical']['train'][direction + '_relations']
    elif readout == 'direct':
        symbol = 'causes_phenotype' if direction == 'forward' else 'inverse:causes_phenotype'
        relations = [bank['relations'][symbol]]
    else:
        raise ValueError('Unknown BMA readout parameterization')
    gene_ids = torch.as_tensor(bank['gene_ids'], device=device)
    result = np.empty((len(profiles), len(gene_ids)), dtype=np.float32)
    if direction == 'forward':
        for start in range(0, len(gene_ids), 512):
            genes = gene_ids[start:start + 512]
            query = model.encode(genes, torch.as_tensor([relations], device=device).expand(len(genes), -1))
            for i, profile in enumerate(profiles):
                if not profile:
                    result[i, start:start + len(genes)] = 0
                    continue
                anchors = torch.as_tensor(profile, device=device)
                values = model.score(query, anchors[None, :].expand(len(genes), -1))
                result[i, start:start + len(genes)] = ((values.max(1).values + values.mean(1)) / 2).cpu().numpy()
    elif direction == 'inverse':
        for i, profile in enumerate(profiles):
            if not profile:
                result[i] = 0
                continue
            anchors = torch.as_tensor(profile, device=device)
            query = model.encode(anchors, torch.as_tensor([relations], device=device).expand(len(anchors), -1))
            for start in range(0, len(gene_ids), 512):
                genes = gene_ids[start:start + 512]
                values = model.score(query, genes[None, :].expand(len(anchors), -1))
                result[i, start:start + len(genes)] = ((values.max(0).values + values.mean(0)) / 2).cpu().numpy()
    else:
        raise ValueError('Invalid BMA direction')
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite BMA scores')
    return result
