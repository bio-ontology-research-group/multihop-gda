"""Sanitized annotation graph and anonymous phenotype-star construction."""
import argparse
from pathlib import Path

import numpy as np

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.data import PreparedData
from compositional_gda.prepare import HP_PREFIX, is_disease


def incidence(triples, column, count):
    pairs = np.unique(triples[:, [column, 1]], axis=0)
    lengths = np.bincount(pairs[:, 0], minlength=count)
    return np.r_[0, np.cumsum(lengths)], pairs[:, 1]


def connectivity(head_ptr, heads, tail_ptr, tails, num_relations):
    result = np.zeros((4, num_relations, num_relations), dtype=bool)
    for node in range(len(head_ptr) - 1):
        h = heads[head_ptr[node]:head_ptr[node + 1]]
        t = tails[tail_ptr[node]:tail_ptr[node + 1]]
        for kind, left, right in ((0, h, h), (1, t, t), (2, h, t), (3, t, h)):
            result[kind][np.ix_(left, right)] = True
    return result


def prepare(source, output):
    """Derive a disease-free graph without changing the verified parent fold."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    data = PreparedData(source)
    removed = {value for name, value in data.entities.items() if is_disease(name)}
    forbidden = {value for name, value in data.relations.items()
                 if 'associated_with' in name or 'causes_phenotype' in name}
    keep = np.asarray([not is_disease(name) for name, value in sorted(data.entities.items(), key=lambda x: x[1])])
    mapping = np.full(data.num_entities, -1, dtype=np.int64)
    mapping[keep] = np.arange(keep.sum())
    triples = data.triples
    selected = keep[triples[:, 0]] & keep[triples[:, 2]] & ~np.isin(triples[:, 1], sorted(forbidden))
    clean = triples[selected].copy()
    clean[:, 0] = mapping[clean[:, 0]]
    clean[:, 2] = mapping[clean[:, 2]]
    entities = {name: int(mapping[value]) for name, value in data.entities.items() if keep[value]}
    if any(is_disease(name) for name in entities) or np.isin(clean[:, 1], list(forbidden)).any():
        raise ValueError('Forbidden disease node or association relation survived')
    half = data.num_relations // 2
    if data.num_relations % 2:
        raise ValueError('Odd relation vocabulary')
    forward = clean[clean[:, 1] < half]
    inverse = clean[clean[:, 1] >= half].copy()
    inverse[:, [0, 2]] = inverse[:, [2, 0]]
    inverse[:, 1] -= half
    if not np.array_equal(np.unique(forward, axis=0), np.unique(inverse, axis=0)):
        raise ValueError('Forward/inverse graph transpose mismatch')
    hp = np.asarray(sorted(value for name, value in entities.items() if name.startswith(HP_PREFIX)), dtype=np.int64)
    hptr, heads = incidence(clean, 0, len(entities))
    tptr, tails = incidence(clean, 2, len(entities))
    base = connectivity(hptr, heads, tptr, tails, data.num_relations)
    target = data.relations['inverse:associated_with']
    if base[:, target, :].any() or base[:, :, target].any():
        raise ValueError('Reserved target relation is not isolated')
    diseases, panel_rows = data.validation_panel(32)
    train_answers = {}
    for gene, disease in data.rows['training']:
        train_answers.setdefault(disease, set()).add(gene)
    train_answers = {d: sorted(v) for d, v in sorted(train_answers.items())}
    used_diseases = sorted(set(diseases) | set(train_answers))
    profiles = {}
    for disease in used_diseases:
        names = sorted(set(data.profiles.get(disease, [])))
        absent = [name for name in names if name not in entities]
        if absent:
            raise ValueError(f'Frozen profile has absent phenotypes: {disease}: {absent[:3]}')
        profiles[disease] = [entities[name] for name in names]
    rng = np.random.default_rng(119)
    permutation = rng.permutation(hp)
    perm_map = dict(zip(hp.tolist(), permutation.tolist()))
    metadata = {'format': 1, 'policy': 'no-permanent-disease-no-GDA-no-causes',
                'parent_identity_sha256': data.identity_sha256, 'parent_files': data.file_digests,
                'entities': entities, 'relations': data.relations, 'num_nodes': len(entities),
                'num_relations': data.num_relations, 'candidate_names': data.candidates,
                'candidate_ids': [entities[g] for g in data.candidates], 'profiles': profiles,
                'training_answers': train_answers, 'panel_diseases': diseases, 'panel_rows': panel_rows,
                'permuted_panel': {d: [perm_map[p] for p in profiles[d]] for d in diseases},
                'permutation_seed': 119, 'permutation_pool': 'all preserved HP vocabulary nodes',
                'target_relation': target, 'symptom_relation': data.relations['has_symptom'],
                'inverse_symptom_relation': data.relations['inverse:has_symptom'],
                'removed_disease_nodes': len(removed), 'parent_edges': len(triples),
                'edges': len(clean), 'hp_nodes': len(hp), 'source_sha256': sha(__file__)}
    output.mkdir(parents=True)
    atomic_savez(output / 'graph.npz', triples=clean, old_to_new=mapping, hp=hp,
                 head_ptr=hptr, heads=heads, tail_ptr=tptr, tails=tails, connectivity=base)
    write_json(output / 'metadata.json', metadata)
    write_json(output / 'COMPLETE.json', {'identity': canonical_sha(metadata),
               'files': {name: sha(output / name) for name in ('graph.npz', 'metadata.json')}})


class StarGraph:
    """A fixed background with one nonparametric patient and an exact relation graph."""
    def __init__(self, directory, device):
        import torch
        from torch_geometric.data import Data
        self.torch, self.Data = torch, Data
        directory = Path(directory)
        complete = read_json(directory / 'COMPLETE.json')
        for name, digest in complete['files'].items():
            if sha(directory / name) != digest:
                raise ValueError(f'Sanitized graph changed: {name}')
        self.meta = read_json(directory / 'metadata.json')
        if canonical_sha(self.meta) != complete['identity']:
            raise ValueError('Sanitized graph identity mismatch')
        self.identity = sha(directory / 'COMPLETE.json')
        archive = np.load(directory / 'graph.npz', allow_pickle=False)
        self.archive = {name: archive[name] for name in archive.files}
        self.hp = set(self.archive['hp'].tolist())
        if any(not set(profile).issubset(self.hp) for profile in self.meta['profiles'].values()):
            raise ValueError('Profile contains a non-HP anchor')
        triples = self.archive['triples']
        self.device = device
        self.edge_index = torch.as_tensor(triples[:, [0, 2]].T.copy(), device=device)
        self.edge_type = torch.as_tensor(triples[:, 1].copy(), device=device)
        self.patient = self.meta['num_nodes']

    def relation_connectivity(self, anchors):
        result = self.archive['connectivity'].copy()
        s, si = self.meta['symptom_relation'], self.meta['inverse_symptom_relation']
        if len(anchors):
            result[0, s, s] = result[1, si, si] = result[2, s, si] = result[3, si, s] = True
        for node in sorted(set(anchors)):
            a = self.archive
            h = a['heads'][a['head_ptr'][node]:a['head_ptr'][node + 1]]
            t = a['tails'][a['tail_ptr'][node]:a['tail_ptr'][node + 1]]
            hh, tt = np.union1d(h, [si]), np.union1d(t, [s])
            for kind, left, right in ((0, hh, hh), (1, tt, tt), (2, hh, tt), (3, tt, hh)):
                result[kind][np.ix_(left, right)] = True
        return result

    def build(self, anchors):
        torch, Data = self.torch, self.Data
        anchors = sorted(set(int(p) for p in anchors))
        if not set(anchors).issubset(self.hp):
            raise ValueError('Anchor is not a preserved HP node')
        p = torch.as_tensor(anchors, dtype=torch.long, device=self.device)
        patient = torch.full_like(p, self.patient)
        star = torch.stack((torch.cat((patient, p)), torch.cat((p, patient))))
        relations = torch.cat((torch.full_like(p, self.meta['symptom_relation']),
                               torch.full_like(p, self.meta['inverse_symptom_relation'])))
        graph = Data(edge_index=torch.cat((self.edge_index, star), dim=1),
                     edge_type=torch.cat((self.edge_type, relations)), num_nodes=self.patient + 1,
                     num_relations=self.meta['num_relations'])
        kinds, source, target = np.nonzero(self.relation_connectivity(anchors))
        graph.relation_graph = Data(edge_index=torch.as_tensor(np.stack((source, target)), device=self.device),
                                    edge_type=torch.as_tensor(kinds, device=self.device),
                                    num_nodes=graph.num_relations, num_relations=4)
        return graph


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
