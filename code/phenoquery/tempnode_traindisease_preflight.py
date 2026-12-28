"""Compare excluded-background incidence with the released CPU relation builder."""
import argparse
import sys
from pathlib import Path

import numpy as np

from compositional_gda.common import canonical_sha, read_json, sha, write_json
from .tempnode_graph import StarGraph


def run(directory, ultra_root, output):
    directory = Path(directory)
    sys.path.insert(0, ultra_root)
    from ultra.tasks import build_relation_graph
    collection = read_json(directory / 'collection.json')
    records = []
    for pair in collection['pairs']:
        graph = StarGraph(directory / pair['directory'], 'cpu')
        first, second = pair['excluded_diseases']
        profile = graph.meta['profiles'][first]
        cases = [('empty', []), ('real', profile), ('swapped', graph.meta['profiles'][second])]
        if pair['pair_index'] == 0:
            cases += [('singleton', profile[:1]), ('duplicate-overlap', profile + profile[:2])]
        for label, anchors in cases:
            augmented = graph.build(anchors)
            predicted = augmented.relation_graph
            expected = build_relation_graph(augmented).relation_graph
            def edges(value):
                return np.unique(np.column_stack((value.edge_type.numpy(), value.edge_index.T.numpy())), axis=0)
            left, right = edges(predicted), edges(expected)
            if predicted.num_nodes != graph.meta['num_relations'] or expected.num_nodes != graph.meta['num_relations']:
                raise ValueError('Reserved relation slots differ')
            if not np.array_equal(left, right):
                raise ValueError('Excluded graph relation connectivity differs from upstream')
            target = graph.meta['target_relation']
            if not np.any(left[:, 1:] == target):
                raise ValueError('Restored GDA target remains isolated')
            records.append({'pair': pair['pair_index'], 'case': label, 'anchors': anchors,
                            'graph_complete_sha256': graph.identity, 'relation_edges': len(left),
                            'typed_edge_sha256': canonical_sha(left.tolist()), 'exact_upstream_cpu_equivalence': True})
            print(pair['pair_index'], label, len(left), flush=True)
    write_json(output, {'status': 'verified', 'collection_complete_sha256': sha(directory / 'COMPLETE.json'),
                        'upstream_tasks_sha256': sha(Path(ultra_root) / 'ultra/tasks.py'),
                        'source_sha256': sha(__file__), 'cases': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('graph-dir', 'ultra-root', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    run(args.graph_dir, args.ultra_root, args.output)
