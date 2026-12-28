"""Explicit empty-set semantics and differentiable carriers for the intersection pilot."""
import torch

from compositional_gda.models import GeometrEPath

OPERATOR = {'name': 'exact-corners-training-carrier-v1', 'gap_coefficient': 1.0,
            'gap_reduction': 'coordinate sum then mean over32 auxiliary slots',
            'strict_empty': 'any lower>upper; propagated through projection; abstain after calibration',
            'carrier': 'midpoint and relu half-extent; relaxed diagnostic only if empty',
            'answers': 'points', 'membership': 'disabled'}


class IntersectionGeometrE(GeometrEPath):
    """Retain the source path map and distinguish a carrier from a valid intersection."""

    def project(self, center, offset, relation):
        return (center * self.center_mul(relation) + self.center_add(relation),
                (offset * self.offset_mul(relation) + self.offset_add(relation)).abs())

    def conjunction(self, anchors, relations, placement):
        batch, branches = anchors.shape
        flat_anchors = anchors.reshape(-1)
        if placement == 'gene':
            path = relations[None, None, :].expand(batch, branches, -1).reshape(batch * branches, -1)
            center, offset = self.encode(flat_anchors, path)
        elif placement == 'shared':
            path = relations[:1][None, None, :].expand(batch, branches, -1).reshape(batch * branches, 1)
            center, offset = self.encode(flat_anchors, path)
        else:
            raise ValueError(placement)
        center, offset = center.reshape(batch, branches, -1), offset.reshape(batch, branches, -1)
        lower, lower_owner = (center - offset).max(1)
        upper, upper_owner = (center + offset).min(1)
        gap = torch.relu(lower - upper)
        empty = (lower > upper).any(-1)
        midpoint = (lower + upper) / 2
        radius = torch.relu((upper - lower) / 2)
        carrier_center, carrier_offset = midpoint, radius
        if placement == 'shared':
            relation = relations[1].expand(batch)
            carrier_center, carrier_offset = self.project(midpoint, radius, relation)
        return {'center': carrier_center, 'offset': carrier_offset, 'gap': gap,
                'empty': empty, 'lower': lower, 'upper': upper,
                'lower_owner': lower_owner, 'upper_owner': upper_owner}

    def carrier_score(self, query, entities):
        return super().score((query['center'], query['offset']), entities)

    def readout(self, anchors, relations, candidates, mode, chunk=2048):
        """Return finite optimization scores plus exact emptiness, never an implicit repair."""
        if mode == 'bma':
            path = relations[None, :].expand(len(anchors), -1)
            encoded = self.encode(anchors, path)
            pieces = []
            for ids in candidates.split(chunk):
                scores = self.score(encoded, ids[None, :].expand(len(anchors), -1))
                pieces.append((scores.max(0).values + scores.mean(0)) / 2)
            return torch.cat(pieces), None
        query = self.conjunction(anchors[None, :], relations, mode)
        pieces = [self.carrier_score(query, ids[None, :])[0] for ids in candidates.split(chunk)]
        return torch.cat(pieces), query
