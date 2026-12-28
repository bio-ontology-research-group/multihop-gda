"""Typed contextual phenotype anchors for clinical profile constants.

For a phenotype p with deduplicated typed forward facts (p, r_j, n_j), j = 1..k, read from the
hash-verified annotation lookup, the anchor is token 0 of the existing CLMPT layer Transformer applied
to the sequence [E(p), estimate_head_emb(E(n_1), R(r_1)), ..., estimate_head_emb(E(n_k), R(r_k))].
estimate_head_emb is the official ComplEx head estimate for the forward role (multiplication by the
conjugate of the forward relation), the same call the official CLMPTLayer uses for a message from a
tail to a head; no learned inverse relation row is used. E and R are the live trainable tables, so
anchors are recomputed on every encode call and gradients reach the phenotype, neighbour and role rows
and the shared Transformer. Sequences are grouped by exact degree k, so the unmasked attention never
sees padding. A phenotype without annotations keeps E(p) exactly. Only constants of clinical profile
queries (type 'profile') are replaced; ontology query constants are untouched. Phenotype IDs, query
graphs and variable counts are unchanged; the anchor is a constant for both CLMPT rounds.

Order: unique annotated phenotypes of one encode call, grouped by ascending degree, ascending phenotype
ID within a degree; annotations in lookup order (forward relation ID, then neighbour ID).
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch


LOOKUP_FORMAT = 'pf-typed-annotation-lookup-v1'
RELATIONS_FORMAT_KEYS = ('appended', 'ordinary_relation_rows', 'relations')
BANK_INVERSE = 'inverse_'
VOCABULARY_INVERSE = 'inverse:'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def vocabulary_name(alias):
    """Graph vocabulary name of a bank clinical relation alias (bank 'inverse_x' is vocabulary 'inverse:x')."""
    return VOCABULARY_INVERSE + alias[len(BANK_INVERSE):] if alias.startswith(BANK_INVERSE) else alias


def check_relation_map(relations, num_relations, clinical_aliases):
    """Verify the complete typed relation map; return the set of appended forward IDs.

    The map holds every relation row of the typed graph: the ordinary rows 0..ordinary-1 (pinned by the map's
    protocol hash) followed by each appended forward role and its inverse, adjacent, in sorted name order.
    clinical_aliases is the bank's relation map, which names only the clinical relations; each must resolve to
    the same ordinary ID in the typed map.
    """
    assert set(relations) == set(RELATIONS_FORMAT_KEYS), sorted(relations)
    ordinary = relations['ordinary_relation_rows']
    mapping = relations['relations']
    assert all(isinstance(value, int) for value in mapping.values())
    assert len(mapping) == num_relations and sorted(mapping.values()) == list(range(num_relations)), 'typed relation IDs must be dense over the typed graph rows'
    ordinary_names = {name for name, value in mapping.items() if value < ordinary}
    assert len(ordinary_names) == ordinary
    for alias, value in clinical_aliases.items():
        name = vocabulary_name(alias)
        assert name in ordinary_names and mapping[name] == value, 'bank clinical relation %s (vocabulary %s) differs from the typed map' % (alias, name)
    appended = relations['appended']
    assert ordinary + 2 * len(appended) == num_relations
    forward_ids = set()
    for position, row in enumerate(appended):
        assert set(row) == {'name', 'forward_id', 'inverse_name', 'inverse_id'}, sorted(row)
        assert row['forward_id'] == ordinary + 2 * position and row['inverse_id'] == row['forward_id'] + 1
        assert row['inverse_name'] == VOCABULARY_INVERSE + row['name']
        assert mapping[row['name']] == row['forward_id'] and mapping[row['inverse_name']] == row['inverse_id']
        forward_ids.add(row['forward_id'])
    assert [row['name'] for row in appended] == sorted(row['name'] for row in appended)
    return forward_ids


def load_lookup(spec, num_entities, num_relations, clinical_aliases):
    """Verify the lookup and relation map against the protocol's typed_inputs record; return (table, receipt).

    clinical_aliases is the bank's relation map (the four clinical relations); see check_relation_map.
    table maps phenotype entity ID to (forward relation IDs, neighbour entity IDs), both tuples.
    """
    lookup_path, relations_path = Path(spec['annotation_lookup_path']), Path(spec['relations_path'])
    assert file_sha256(lookup_path) == spec['annotation_lookup_sha256'], 'annotation lookup hash mismatch'
    assert file_sha256(relations_path) == spec['relations_sha256'], 'typed relation map hash mismatch'
    relations = json.loads(relations_path.read_text())
    ordinary = relations['ordinary_relation_rows']
    assert ordinary == spec['ordinary_relation_rows'] and num_relations == spec['typed_relation_rows']
    forward_ids = check_relation_map(relations, num_relations, clinical_aliases)
    lookup = json.loads(lookup_path.read_text())
    assert lookup['format'] == LOOKUP_FORMAT
    table = {}
    previous = -1
    roles = Counter()
    degrees = Counter()
    for row in lookup['phenotypes']:
        phenotype = int(row['phenotype_entity_id'])
        assert previous < phenotype < num_entities, 'phenotypes must be strictly ascending and inside the entity table'
        previous = phenotype
        pairs = [(int(a['forward_relation_id']), int(a['neighbor_entity_id'])) for a in row['annotations']]
        assert pairs and pairs == sorted(set(pairs)), 'annotations must be non-empty, deduplicated and ordered'
        for annotation in row['annotations']:
            assert int(annotation['inverse_relation_id']) == int(annotation['forward_relation_id']) + 1
        for relation, neighbour in pairs:
            assert relation in forward_ids and 0 <= neighbour < num_entities
            roles[relation] += 1
        degrees[len(pairs)] += 1
        table[phenotype] = (tuple(r for r, _ in pairs), tuple(n for _, n in pairs))
    total = sum(roles.values())
    assert total == spec['forward_facts'] and len(table) == spec['annotated_phenotypes'], (total, len(table))
    receipt = {'annotated_phenotypes': len(table), 'forward_facts': total, 'degree_histogram': {str(k): degrees[k] for k in sorted(degrees)},
               'roles_used': len(roles), 'ordinary_relation_rows': ordinary, 'typed_relation_rows': num_relations,
               'annotation_lookup_sha256': spec['annotation_lookup_sha256'], 'relations_sha256': spec['relations_sha256']}
    return table, receipt


class TypedAnchors:
    """Stateless contextualizer; holds only the immutable lookup table, never embeddings."""

    def __init__(self, table, receipt):
        self.table = table
        self.receipt = receipt

    def contextualize(self, model, gathered, entity_ids, profile_flags):
        """Return gathered with annotated profile-constant rows replaced by their anchors."""
        assert len(entity_ids) == len(profile_flags) == gathered.size(0)
        annotated = sorted({int(e) for e, flag in zip(entity_ids, profile_flags) if flag and int(e) in self.table})
        if not annotated:
            return gathered
        by_degree = defaultdict(list)
        for phenotype in annotated:
            by_degree[len(self.table[phenotype][0])].append(phenotype)
        anchors, order = [], []
        for degree in sorted(by_degree):
            phenotypes = by_degree[degree]
            relations = [r for p in phenotypes for r in self.table[p][0]]
            neighbours = [n for p in phenotypes for n in self.table[p][1]]
            own = model.nbp.get_entity_emb(phenotypes)
            messages = model.nbp.estimate_head_emb(model.nbp.get_entity_emb(neighbours), model.nbp.get_relation_emb(relations))
            tokens = torch.cat([own[:, None, :], messages.view(len(phenotypes), degree, -1)], dim=1)
            anchors.append(model.layer.transformer(tokens)[:, 0, :])
            order.extend(phenotypes)
        base = gathered.size(0)
        position = {phenotype: base + i for i, phenotype in enumerate(order)}
        index = [position[int(e)] if flag and int(e) in position else i for i, (e, flag) in enumerate(zip(entity_ids, profile_flags))]
        return torch.cat([gathered] + anchors, dim=0)[torch.tensor(index, device=gathered.device)]
