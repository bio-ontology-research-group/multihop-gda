"""Scientific exact-connectivity comparison against the released CPU construction."""
import argparse
import sys
from pathlib import Path

import numpy as np

from compositional_gda.common import canonical_sha, sha, write_json
from .tempnode_graph import StarGraph


def run(graph_dir, ultra_root, output):
    sys.path.insert(0, ultra_root)
    from ultra.tasks import build_relation_graph
    graph = StarGraph(graph_dir, 'cpu')
    meta = graph.meta
    disease = meta['panel_diseases'][0]
    profile = meta['profiles'][disease]
    cases = [('empty', []), ('singleton', profile[:1]), ('actual-profile', profile),
             ('permuted-profile', meta['permuted_panel'][disease]),
             ('duplicate-overlap', profile + profile[:2])]
    records = []
    for label, anchors in cases:
        augmented = graph.build(anchors)
        predicted = augmented.relation_graph
        expected = build_relation_graph(augmented).relation_graph
        def edges(value):
            return np.unique(np.column_stack((value.edge_type.numpy(), value.edge_index.T.numpy())), axis=0)
        left, right = edges(predicted), edges(expected)
        if predicted.num_nodes != meta['num_relations'] or expected.num_nodes != meta['num_relations']:
            raise ValueError('Reserved relation slots were dropped')
        if not np.array_equal(left, right):
            raise ValueError(f'Incremental relation connectivity differs from upstream CPU: {label}')
        target = meta['target_relation']
        if np.any(left[:, 1:] == target):
            raise ValueError('Absent GDA target gained connectivity')
        records.append({'case': label, 'anchors': anchors, 'unique_anchors': len(set(anchors)),
                        'relation_edges': len(left), 'typed_edge_sha256': canonical_sha(left.tolist()),
                        'exact_upstream_cpu_equivalence': True})
        print(label, len(left), flush=True)
    write_json(output, {'status': 'verified', 'graph_complete_sha256': graph.identity,
                        'upstream_tasks_sha256': sha(Path(ultra_root) / 'ultra/tasks.py'),
                        'source_sha256': sha(__file__), 'cases': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph-dir', required=True)
    parser.add_argument('--ultra-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.graph_dir, args.ultra_root, args.output)
