"""Recursive ontology-preimage GeometrE with explicit geometric-empty carriers."""
import torch

from compositional_gda.axiom_queries import intersection_count, projection_depth, role_identity, shape
from compositional_gda.models import GeometrEPath


OPERATOR = {
    'version': 'recursive-geometre-one-I-carrier-v1',
    'answers': 'class point centers; surrogate retrieval, not literal class-box containment',
    'projection': 'explicit ontology-preimage role IDs; independent affine center/width then abs',
    'intersection': 'max lower/min upper; exact geometric flag, finite midpoint/ReLU-width carrier',
    'empty': 'propagate through P; strict abstention zero credit; tied ranks descriptive only',
    'gap': 'sum coordinate deficit once at I; mean over auxiliary query slots, coefficient1',
    'membership': 'disabled',
}


def numeric(node, entities, relations):
    """Resolve ontology P through an explicit preimage symbol, never a forward default."""
    if node[0] == 'a':
        return ('a', entities[node[1]])
    if node[0] == 'p':
        symbol = role_identity(node[1])
        if symbol not in relations:
            raise ValueError('Missing explicit ontology-preimage role: ' + symbol)
        return ('p', relations[symbol], numeric(node[2], entities, relations))
    return ('i', tuple(numeric(child, entities, relations) for child in node[1]))


class RecursiveGeometrE(GeometrEPath):
    """Add recursive dispatch without changing the existing path model's parameters."""
    def __init__(self, *args, **kwargs):
        mode = kwargs.setdefault('membership_mode', 'disabled')
        if mode != 'disabled':
            raise ValueError('The reviewed recursive adapter requires membership disabled')
        if kwargs.get('answer_embedding', False):
            raise ValueError('The reviewed adapter uses center-table class points')
        super().__init__(*args, **kwargs)

    def encode_queries(self, queries):
        if not queries:
            raise ValueError('An empty structural batch is invalid')
        pattern = shape(queries[0])
        if any(shape(node) != pattern for node in queries):
            raise ValueError('A structural batch mixes query shapes')
        if any(intersection_count(node) > 1 or projection_depth(node) > 2 for node in queries):
            raise ValueError('Query exceeds the reviewed one-I/two-projection scope')
        return self._recursive(queries)

    def _recursive(self, queries):
        device = self.center_embedding.weight.device
        kind = queries[0][0]
        if kind == 'a':
            anchors = torch.as_tensor([node[1] for node in queries], device=device)
            center = self.center_embedding(anchors)
            offset = self.offset_embedding(anchors).abs()
            return {'center': center, 'offset': offset,
                    'empty': torch.zeros(len(queries), dtype=torch.bool, device=device),
                    'gap': torch.zeros(len(queries), dtype=center.dtype, device=device),
                    'maximum_gap': torch.zeros(len(queries), dtype=center.dtype, device=device)}
        if kind == 'p':
            child = self._recursive([node[2] for node in queries])
            relations = torch.as_tensor([node[1] for node in queries], device=device)
            center = child['center'] * self.center_mul(relations) + self.center_add(relations)
            offset = (child['offset'] * self.offset_mul(relations) + self.offset_add(relations)).abs()
            return dict(child, center=center, offset=offset)
        if kind != 'i':
            raise ValueError('Unsupported numeric query kind')
        branches = [self._recursive([node[1][index] for node in queries])
                    for index in range(len(queries[0][1]))]
        lower = torch.stack([child['center'] - child['offset'] for child in branches]).amax(0)
        upper = torch.stack([child['center'] + child['offset'] for child in branches]).amin(0)
        deficit = torch.relu(lower - upper)
        empty = (lower > upper).any(-1) | torch.stack([child['empty'] for child in branches]).any(0)
        gap = deficit.sum(-1) + torch.stack([child['gap'] for child in branches]).sum(0)
        return {'center': (lower + upper) / 2, 'offset': torch.relu((upper - lower) / 2),
                'empty': empty, 'gap': gap, 'maximum_gap': deficit.amax(-1)}

    def carrier_score(self, query, entities, negative=False):
        return super().score((query['center'], query['offset']), entities, negative=negative)

    def strict_scores(self, query, entities):
        """Return tied geometric-empty rows plus a mandatory abstention mask."""
        scores = self.carrier_score(query, entities)
        return scores.masked_fill(query['empty'][:, None], 0), query['empty']

    @staticmethod
    def gap_loss(query):
        return query['gap'].mean()
