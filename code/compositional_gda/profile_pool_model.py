"""Recovered learned set aggregation, explicitly distinct from geometric intersection."""
import torch
from torch import nn

from compositional_gda.models import GeometrEPath


class MAB(nn.Module):
    def __init__(self, dim, num_heads, ff_mult=2):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.ReLU(), nn.Linear(dim * ff_mult, dim))

    def forward(self, query, values, key_padding_mask=None):
        hidden = self.norm1(query + self.attn(query, values, values, key_padding_mask=key_padding_mask)[0])
        return self.norm2(hidden + self.ff(hidden))


class SAB(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.mab = MAB(dim, num_heads)

    def forward(self, values, padding_mask=None):
        return self.mab(values, values, key_padding_mask=padding_mask)


class PMA(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, 1, dim))
        self.mab = MAB(dim, num_heads)

    def forward(self, values, padding_mask=None):
        seed = self.S.expand(values.shape[0], -1, -1)
        return self.mab(seed, values, key_padding_mask=padding_mask)


class LearnedProfilePool(nn.Module):
    """Historical center head and sigmoid-gated mean width with guarded masks."""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        width = 2 * dim
        self.input_proj = nn.Linear(width, width)
        self.sab = SAB(width, num_heads)
        self.pma = PMA(width, num_heads)
        self.center_head = nn.Linear(width, dim)
        self.offset_gate = nn.Sequential(nn.Linear(width, dim), nn.Sigmoid())

    def forward(self, centers, offsets, padding_mask):
        if (centers.ndim != 3 or offsets.shape != centers.shape or padding_mask.dtype != torch.bool
                or padding_mask.shape != centers.shape[:2] or torch.any(padding_mask.all(1))):
            raise ValueError('Nonempty profiles and exact boolean padding masks required')
        hidden = self.input_proj(torch.cat([centers, offsets], dim=-1))
        hidden = self.sab(hidden, padding_mask=padding_mask)
        pooled = self.pma(hidden, padding_mask=padding_mask).squeeze(1)
        count = (~padding_mask).to(offsets.dtype).sum(1, keepdim=True)
        mean_width = offsets.masked_fill(padding_mask.unsqueeze(-1), 0).sum(1) / count
        return self.center_head(pooled), self.offset_gate(pooled) * mean_width


class ProfileGeometrE(GeometrEPath):
    """Clinical HP-only set input followed by existing inverse disease/gene projections."""
    def __init__(self, num_entities, num_relations, hp_ids, inverse_relations, dim=100):
        super().__init__(num_entities, num_relations, dim, 20, alpha=.2,
                         answer_embedding=False, membership_mode='disabled')
        if len(inverse_relations) != 2:
            raise ValueError('Exactly two inverse clinical projection roles required')
        self.allowed_hp_ids = frozenset(int(value) for value in hp_ids)
        self.inverse_relations = tuple(int(value) for value in inverse_relations)
        self.profile_pool = LearnedProfilePool(dim, num_heads=4)

    def encode_profiles(self, profiles, pad_to=None, return_pooled=False):
        if not profiles or any(not len(profile) for profile in profiles):
            raise ValueError('Empty profiles abstain externally; they cannot enter attention')
        values = [[int(value) for value in profile] for profile in profiles]
        if any(len(set(profile)) != len(profile) or not set(profile) <= self.allowed_hp_ids for profile in values):
            raise ValueError('Profile input must contain unique observed HP IDs only')
        maximum = max(map(len, values))
        if pad_to is not None and pad_to < maximum:
            raise ValueError('Padding width truncates an observed profile')
        maximum = maximum if pad_to is None else int(pad_to)
        device = self.center_embedding.weight.device
        identifiers = torch.zeros((len(values), maximum), dtype=torch.long, device=device)
        mask = torch.ones_like(identifiers, dtype=torch.bool)
        for row, profile in enumerate(values):
            identifiers[row, :len(profile)] = torch.as_tensor(profile, device=device)
            mask[row, :len(profile)] = False
        pooled = self.profile_pool(self.center_embedding(identifiers), torch.abs(self.offset_embedding(identifiers)), mask)
        center, width = pooled
        for relation in self.inverse_relations:
            role = torch.full((len(values),), relation, dtype=torch.long, device=device)
            center = center * self.center_mul(role) + self.center_add(role)
            width = torch.abs(width * self.offset_mul(role) + self.offset_add(role))
        query = center, width
        return (query, pooled) if return_pooled else query
