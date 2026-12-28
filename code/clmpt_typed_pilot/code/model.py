"""CLMPT query model for the typed PF pilot: shared joint-query cosine and separate-branch product AND.

Built by the pinned original constructor (original_model.QueryModel, official CLMPT layer, ComplEx
initializer) with the packed lookup variant installed, so parameters are created in the same order from the
same seeded generator; no parameter is added. Adapted from code/clmpt_suite/query/code/model.py
(sha256 65f2b360...), which also provides branch_queries unchanged.

shared       the frozen model: one joint profile query (k phenotype atoms into e1, e1 into f), Transformer
             aggregation, score cosine(representation, gene).
and_product  each phenotype of a k-phenotype profile is encoded as its own single-phenotype two-hop branch
             (s0 into e1, e1 into f), each with its own disease variable. Profile score of gene g is
             mean over branches of log_sigmoid(cosine(branch_i, g) / AND_INNER_TEMPERATURE), the normalized
             log-product of branch sigmoids, with AND_INNER_TEMPERATURE fixed at 1.0. The clinical contrastive
             loss divides that profile score by the frozen temperature. Training and inference call the same
             per-profile scorer, branch_product_scores. There is no single pooled representation whose dot or
             cosine reproduces this score.

Ontology rows are scored identically under both encoders (cosine over temperature). Typed graph mode only
changes clinical profile constants through model.typed_anchors (packed_encode, typed_anchor).
"""
import torch
import torch.nn.functional as F

from original_model import QueryModel as OriginalQueryModel
from packed_encode import install


ENCODERS = ('shared', 'and_product')
AND_INNER_TEMPERATURE = 1.0
CANDIDATE_CHUNK = 4096
READOUTS = {'shared': 'joint_query_cosine', 'and_product': 'mean_log_sigmoid_branch_cosine_inner_t1'}
SCORE_SEMANTICS = {
    'shared': 'representation = encoder output for the joint profile query; score = cosine(representation, gene embedding)',
    'and_product': 'score = mean over single-phenotype branches of log_sigmoid(cosine(branch, gene) / 1.0); '
                   'saved branch representations are unit vectors with per-profile branch counts; no pooled vector reproduces the score',
}


def branch_queries(query):
    """Single-phenotype two-hop branches of one joint clinical profile query, in atom order."""
    assert query['type'] == 'profile'
    atoms = query['atoms']
    last = atoms[-1]
    assert last[0] == 'e1' and last[2] == 'f' and len(atoms) - 1 == len(query['hp_ids'])
    branches = []
    for head, role, tail in atoms[:-1]:
        assert tail == 'e1'
        hp = query['constants'][head]
        branches.append({'type': 'profile', 'hp_ids': [hp], 'constants': {'s0': hp}, 'atoms': [['s0', role, 'e1'], ['e1', last[1], 'f']]})
    assert sorted(branch['hp_ids'][0] for branch in branches) == sorted(query['hp_ids'])
    assert len({branch['hp_ids'][0] for branch in branches}) == len(branches), 'duplicate phenotype branch'
    return branches


def branch_product_scores(unit_branches, unit_genes):
    """One profile: unit branch vectors [k, d] and unit gene vectors [c, d] to scores [c]."""
    return F.logsigmoid((unit_branches @ unit_genes.T) / AND_INNER_TEMPERATURE).mean(0)


class PilotQueryModel(OriginalQueryModel):
    def __init__(self, pretrained, allowed_hp_ids, encoder, typed_anchors=None, device='cuda', temperature=.1):
        assert encoder in ENCODERS
        super().__init__(pretrained, allowed_hp_ids, device=device, temperature=temperature)
        install(self, typed_anchors)
        self.encoder = encoder

    def unit_branches(self, queries):
        """Unit branch vectors of all profiles in order, and the branch count of each profile."""
        branches, counts = [], []
        for query in queries:
            parts = branch_queries(query)
            branches.extend(parts)
            counts.append(len(parts))
        return F.normalize(self.encode(branches), dim=-1), counts

    def unit_genes(self, ids):
        return F.normalize(self.nbp._entity_embedding(ids), dim=-1)

    def profile_scores(self, queries, candidates):
        """Scores [profiles, candidates] and the replay payload; shared is unchunked as pinned, AND uses fixed candidate chunks."""
        if self.encoder == 'shared':
            representation = self.encode(queries)
            return F.normalize(representation, dim=-1) @ self.unit_genes(candidates).T, {'representation': representation}
        unit, counts = self.unit_branches(queries)
        rows = []
        for part in unit.split(counts):
            rows.append(torch.cat([branch_product_scores(part, self.unit_genes(candidates[start:start + CANDIDATE_CHUNK]))
                                   for start in range(0, len(candidates), CANDIDATE_CHUNK)]))
        return torch.stack(rows), {'branch_representation': unit, 'branch_counts': torch.tensor(counts)}

    def suite_loss(self, queries, positive, negative, ontology_rows, ontology_loss):
        """Contrastive loss over one update; ontology rows always use cosine over temperature."""
        assert len(queries) == len(positive) == len(negative) and ontology_loss is True
        if self.encoder == 'shared':
            representation = self.encode(queries)
            target = self.nbp._entity_embedding(positive)
            negatives = self.nbp._entity_embedding(negative)
            positive_score = F.cosine_similarity(representation, target, dim=-1) / self.temperature
            negative_score = F.cosine_similarity(representation[:, None, :], negatives, dim=-1) / self.temperature
            logits = torch.cat([positive_score[:, None], negative_score], dim=1)
        else:
            parts = []
            if ontology_rows:
                representation = self.encode(queries[:ontology_rows])
                target = self.nbp._entity_embedding(positive[:ontology_rows])
                negatives = self.nbp._entity_embedding(negative[:ontology_rows])
                positive_score = F.cosine_similarity(representation, target, dim=-1) / self.temperature
                negative_score = F.cosine_similarity(representation[:, None, :], negatives, dim=-1) / self.temperature
                parts.append(torch.cat([positive_score[:, None], negative_score], dim=1))
            unit, counts = self.unit_branches(queries[ontology_rows:])
            candidates = torch.cat([positive[ontology_rows:, None], negative[ontology_rows:]], dim=1)
            rows = [branch_product_scores(part, self.unit_genes(candidates[row])) for row, part in enumerate(unit.split(counts))]
            parts.append(torch.stack(rows) / self.temperature)
            logits = torch.cat(parts, dim=0)
        labels = torch.zeros(len(queries), device=logits.device, dtype=torch.long)
        return F.cross_entropy(logits, labels)
