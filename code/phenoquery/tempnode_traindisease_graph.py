"""Pair-excluded TRAIN disease bridges for anonymous-patient diagnostics."""
import argparse
import copy
from pathlib import Path

import numpy as np

from compositional_gda.common import atomic_savez, canonical_sha, read_json, sha, write_json
from compositional_gda.data import PreparedData
from .tempnode_graph import StarGraph, incidence, connectivity
from compositional_gda.prepare import is_disease


def prepare(source, base, panel_path, output):
    """Archive eight compact backgrounds with exact paired-disease exclusions."""
    output, base = Path(output), Path(base)
    if output.exists():
        raise FileExistsError(output)
    data = PreparedData(source)
    panel = read_json(panel_path)
    complete = read_json(base / 'COMPLETE.json')
    for name, digest in complete['files'].items():
        if sha(base / name) != digest:
            raise ValueError('Disease-free base changed')
    if panel['graph_complete_sha256'] != sha(base / 'COMPLETE.json'):
        raise ValueError('Panel does not belong to disease-free control')
    meta = read_json(base / 'metadata.json')
    if canonical_sha(meta) != complete['identity'] or meta['parent_identity_sha256'] != data.identity_sha256:
        raise ValueError('Prepared source identity differs')
    archive = np.load(base / 'graph.npz', allow_pickle=False)
    clean, hp = archive['triples'], archive['hp']
    train_answers = {}
    for gene, disease in data.rows['training']:
        train_answers.setdefault(disease, set()).add(gene)
    train = sorted(train_answers)
    heldout = {d for split in ('validation', 'test') for _, d in data.rows[split]}
    if set(train) & heldout or not set(panel['diseases']).issubset(train):
        raise ValueError('Disease split boundary differs')
    relations, half = data.relations, data.num_relations // 2
    allowed = [relations[x] for x in ('associated_with', 'has_symptom', 'inverse:associated_with', 'inverse:has_symptom')]
    source_edges = data.triples[np.isin(data.triples[:, 1], allowed)]
    names = {value: name for name, value in data.entities.items()}
    expected_forward = {(data.entities[g], relations['associated_with'], data.entities[d]) for g, d in data.rows['training']}
    expected_forward |= {(data.entities[d], relations['has_symptom'], data.entities[p]) for d in train for p in set(data.profiles[d])}
    actual_forward = {tuple(x) for x in source_edges if x[1] < half}
    if actual_forward != expected_forward:
        raise ValueError('TRAIN bridge graph differs from complete source supervision/profiles')
    output.mkdir(parents=True)
    records = []
    for pair in range(8):
        excluded = panel['diseases'][2 * pair:2 * pair + 2]
        retained = [d for d in train if d not in excluded]
        entities = dict(meta['entities'])
        entities.update({d: len(meta['entities']) + i for i, d in enumerate(retained)})
        mapping = np.full(data.num_entities, -1, dtype=np.int64)
        for name, index in entities.items():
            mapping[data.entities[name]] = index
        keep = (mapping[source_edges[:, 0]] >= 0) & (mapping[source_edges[:, 2]] >= 0)
        bridges = source_edges[keep].copy()
        bridges[:, 0] = mapping[bridges[:, 0]]
        bridges[:, 2] = mapping[bridges[:, 2]]
        triples = np.concatenate((clean, bridges))
        forward = np.unique(triples[triples[:, 1] < half], axis=0)
        inverse = triples[triples[:, 1] >= half].copy()
        inverse[:, [0, 2]] = inverse[:, [2, 0]]
        inverse[:, 1] -= half
        if not np.array_equal(forward, np.unique(inverse, axis=0)):
            raise ValueError('Pair graph inverse mismatch')
        if set(excluded) & entities.keys() or heldout & entities.keys():
            raise ValueError('Excluded or heldout disease survived')
        forbidden = [v for k, v in relations.items() if 'causes_phenotype' in k]
        if np.isin(triples[:, 1], forbidden).any():
            raise ValueError('Materialized causes shortcut survived')
        hptr, heads = incidence(triples, 0, len(entities))
        tptr, tails = incidence(triples, 2, len(entities))
        conn = connectivity(hptr, heads, tptr, tails, data.num_relations)
        target = meta['target_relation']
        if not (conn[:, target, :].any() and conn[:, :, target].any()):
            raise ValueError('Restored target is unexpectedly isolated')
        receipt = {}
        for disease in excluded:
            profile = set(data.profiles[disease])
            rows = []
            for gene in sorted(train_answers[disease]):
                supported = [d for d in retained if gene in train_answers[d]]
                jaccards = [len(profile & set(data.profiles[d])) / len(profile | set(data.profiles[d])) for d in supported]
                rows.append({'gene': gene, 'remaining_TRAIN_association_degree': len(supported),
                             'direct_shared_phenotype_bridge': any(profile & set(data.profiles[d]) for d in supported),
                             'maximum_answer_sharing_profile_jaccard': max(jaccards, default=0.0)})
            receipt[disease] = rows
        pair_meta = dict(meta)
        pair_meta.pop('permuted_panel', None)
        pair_meta.update(policy='TRAIN-disease-bridges-exclude-fixed-pair-no-causes', entities=entities,
                         num_nodes=len(entities), edges=len(triples), pair_index=pair, excluded_diseases=excluded,
                         retained_TRAIN_diseases=retained, removed_disease_nodes=sum(is_disease(n) for n in data.entities) - len(retained),
                         base_removed_disease_nodes=meta['removed_disease_nodes'], base_complete_sha256=sha(base / 'COMPLETE.json'),
                         panel_sha256=sha(panel_path), source_sha256=sha(__file__),
                         training_answers={d: sorted(train_answers[d]) for d in train},
                         profiles={d: [meta['entities'][p] for p in sorted(set(data.profiles[d]))] for d in train},
                         panel_diseases=panel['diseases'], panel_rows=[(g, d) for d in panel['diseases'] for g in panel['answers'][d]],
                         bridge_support=receipt, restored_bridge_edges=len(bridges), base_edges=len(clean))
        directory = output / f'pair-{pair:02d}'
        directory.mkdir()
        atomic_savez(directory / 'graph.npz', triples=triples, old_to_new=mapping, hp=hp,
                     head_ptr=hptr, heads=heads, tail_ptr=tptr, tails=tails, connectivity=conn)
        write_json(directory / 'metadata.json', pair_meta)
        write_json(directory / 'COMPLETE.json', {'identity': canonical_sha(pair_meta),
                   'files': {name: sha(directory / name) for name in ('graph.npz', 'metadata.json')}})
        records.append({'pair_index': pair, 'directory': directory.name, 'excluded_diseases': excluded,
                        'complete_sha256': sha(directory / 'COMPLETE.json')})
        print(f'Prepared pair {pair}: {len(triples)} edges', flush=True)
    collection = {'format': 1, 'policy': 'TRAIN-bridges-pair-excluded', 'pairs': records,
                  'panel_sha256': sha(panel_path), 'base_complete_sha256': sha(base / 'COMPLETE.json'),
                  'prepared_identity_sha256': data.identity_sha256, 'source_sha256': sha(__file__)}
    write_json(output / 'collection.json', collection)
    write_json(output / 'COMPLETE.json', {'collection_sha256': sha(output / 'collection.json'),
               'files': {str(p.relative_to(output)): sha(p) for p in output.rglob('*') if p.is_file()}})


class PairGraphs:
    """Switch one CUDA background while retaining exact CPU pair archives."""
    def __init__(self, directory, device):
        self.directory, self.device = Path(directory), device
        complete = read_json(self.directory / 'COMPLETE.json')
        for name, digest in complete['files'].items():
            if sha(self.directory / name) != digest:
                raise ValueError('Pair collection changed: ' + name)
        self.collection = read_json(self.directory / 'collection.json')
        self.identity = sha(self.directory / 'COMPLETE.json')
        self.cache = []
        for pair in self.collection['pairs']:
            graph = StarGraph(self.directory / pair['directory'], 'cpu')
            if graph.identity != pair['complete_sha256']:
                raise ValueError('Cached pair identity differs')
            self.cache.append(graph)
        self.active = None
        self.graph = None
        self.activate(0)
        self.meta = self.graph.meta

    def activate(self, pair):
        if self.active == pair:
            return
        self.graph = None
        self.graph = copy.copy(self.cache[pair])
        self.graph.device = self.device
        self.graph.edge_index = self.graph.edge_index.to(self.device)
        self.graph.edge_type = self.graph.edge_type.to(self.device)
        self.active = pair
        self.patient = self.graph.patient

    def build(self, anchors):
        return self.graph.build(anchors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'base', 'panel', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    prepare(args.source, args.base, args.panel, args.output)
