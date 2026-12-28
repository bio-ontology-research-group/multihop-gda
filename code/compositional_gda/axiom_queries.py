"""Canonical ontology query trees and bounded sound filter-only class licenses."""
from collections import defaultdict, deque
import json


SEMANTICS = {
    'version': 'ontology-class-query-v1',
    'P': 'preimage: named subclass of an existential restriction',
    'answers': 'complete collected asserted named-class answers; no entailment-completeness claim',
    'contrasts': 'unknown classes after sound partial licensed-positive filtering',
    'normalization': 'sort and deduplicate I children; preserve emitted AST separately',
    'supported': 'Anchor/P/I; first pilot at most one I and projection depth at most two',
}


def canonical(node):
    """Return a hashable commutative-I key without discarding source provenance."""
    op = node['op']
    if op == 'Anchor':
        return ('a', str(node['iri']))
    if op == 'P':
        return ('p', str(node['role']), canonical(node['child']))
    if op == 'I':
        children = tuple(sorted(set(canonical(child) for child in node['children']), key=key))
        if not children:
            raise ValueError('Empty conjunction is outside this adapter')
        return children[0] if len(children) == 1 else ('i', children)
    raise ValueError('Unsupported query operator: ' + str(op))


def key(node):
    return json.dumps(node, separators=(',', ':'), ensure_ascii=True)


def subtrees(node):
    yield node
    if node[0] == 'p':
        yield from subtrees(node[2])
    elif node[0] == 'i':
        for child in node[1]:
            yield from subtrees(child)


def shape(node):
    if node[0] == 'a':
        return 'Anchor'
    if node[0] == 'p':
        return 'P(' + shape(node[2]) + ')'
    return 'I(' + ','.join(shape(child) for child in node[1]) + ')'


def intersection_count(node):
    return sum(child[0] == 'i' for child in subtrees(node))


def projection_depth(node):
    if node[0] == 'a':
        return 0
    if node[0] == 'p':
        return 1 + projection_depth(node[2])
    return max(projection_depth(child) for child in node[1])


def decompositions(node):
    """Yield only sound conjunction eliminations, retaining an existential prefix."""
    if node[0] == 'i':
        for child in node[1]:
            yield child
            yield from decompositions(child)
    elif node[0] == 'p':
        for child in decompositions(node[2]):
            yield ('p', node[1], child)


def role_identity(role):
    return 'ontology-preimage:' + role


class NamedHierarchy:
    """Compute only sourced named-class subclass/equivalence closure."""
    def __init__(self, edges=(), equivalences=()):
        self.children = defaultdict(set)
        for lower, upper in edges:
            self.children[upper].add(lower)
        for left, right in equivalences:
            self.children[left].add(right)
            self.children[right].add(left)
        self.cache = {}

    def descendants(self, name):
        if name not in self.cache:
            seen, queue = {name}, deque([name])
            while queue:
                for child in self.children[queue.popleft()]:
                    if child not in seen:
                        seen.add(child)
                        queue.append(child)
            self.cache[name] = frozenset(seen)
        return self.cache[name]

    def expand(self, values):
        result = set()
        for value in values:
            result.update(self.descendants(value))
        return result


class AxiomQueryBank:
    """Separate sampled asserted positives from finite, sound licensed masks."""
    def __init__(self, records, classes, subclass_edges=(), equivalences=(), selected_keys=None, extra_filter_keys=()):
        self.classes = frozenset(classes)
        self.subclass_edges = tuple(tuple(edge) for edge in subclass_edges)
        self.equivalences = tuple(tuple(edge) for edge in equivalences)
        if any(not set(edge) <= self.classes for edge in self.subclass_edges + self.equivalences):
            raise ValueError('Hierarchy ID is outside the declared class pool')
        self.hierarchy = NamedHierarchy(self.subclass_edges, self.equivalences)
        self.asserted = defaultdict(set)
        self.provenance = defaultdict(list)
        for record in records:
            node = canonical(record['query'])
            answer = record['answer']
            if any(child[1] not in self.classes for child in subtrees(node) if child[0] == 'a'):
                raise ValueError('Anchor/filler is outside the declared class pool')
            if answer not in self.classes:
                raise ValueError('Asserted answer is outside the declared class pool')
            self.asserted[node].add(answer)
            self.provenance[node].append(record)
        selected = set(self.asserted) if selected_keys is None else set(selected_keys)
        if not selected <= self.asserted.keys():
            raise ValueError('Selected query lacks collected asserted positives')
        if any(intersection_count(q) > 1 or projection_depth(q) > 2 for q in selected):
            raise ValueError('First adapter bank exceeds reviewed one-I/two-projection scope')
        self.queries = tuple(sorted(selected, key=key))
        helpers = set(extra_filter_keys)
        if any(intersection_count(q) > 1 or projection_depth(q) > 2 for q in helpers):
            raise ValueError('Filter helper exceeds reviewed structural scope')
        if any(child[1] not in self.classes for node in helpers for child in subtrees(node) if child[0] == 'a'):
            raise ValueError('Filter helper class lies outside the class pool')
        self.extra_filter_keys = tuple(sorted(helpers, key=key))
        universe = set(child for node in selected | helpers for child in subtrees(node))
        self.licensed = {node: self.hierarchy.expand(self.asserted.get(node, ())) & self.classes
                         for node in universe}
        self.rule_additions = {name: defaultdict(set) for name in ('named_closure', 'reflexivity', 'I_elimination', 'I_introduction', 'filler_monotonicity')}
        for node in universe:
            self.rule_additions['named_closure'][node].update(self.licensed[node] - self.asserted.get(node, set()))
            if node[0] == 'a':
                added = self.hierarchy.descendants(node[1]) & self.classes
                self.rule_additions['reflexivity'][node].update(added - self.licensed[node])
                self.licensed[node].update(added)
        atomic_roles = defaultdict(set)
        for node, answers in self.asserted.items():
            expanded = self.hierarchy.expand(answers) & self.classes
            for derived in (node, *decompositions(node)):
                if derived != node and derived in universe:
                    self.rule_additions['I_elimination'][derived].update(expanded - self.licensed[derived])
                    self.licensed[derived].update(expanded)
                if derived[0] == 'p' and derived[2][0] == 'a':
                    atomic_roles[(derived[1], derived[2][1])].update(expanded)
        ordered = sorted(universe, key=key)
        self.iterations = 0
        while True:
            changed = False
            self.iterations += 1
            for node in ordered:
                proposals = []
                if node[0] == 'i':
                    joint = set.intersection(*(self.licensed[child] for child in node[1]))
                    proposals.append(('I_introduction', node, joint))
                    for child in node[1]:
                        proposals.append(('I_elimination', child, self.licensed[node]))
                elif node[0] == 'p':
                    values = set()
                    for filler in self.licensed[node[2]]:
                        values.update(atomic_roles.get((node[1], filler), ()))
                    proposals.append(('filler_monotonicity', node, values))
                    if node[2][0] == 'a':
                        role_key = (node[1], node[2][1])
                        fresh = self.licensed[node] - atomic_roles[role_key]
                        if fresh:
                            atomic_roles[role_key].update(fresh)
                            changed = True
                for rule, target, values in proposals:
                    added = set(values) - self.licensed[target]
                    if added:
                        self.licensed[target].update(added)
                        self.rule_additions[rule][target].update(added)
                        changed = True
            if not changed:
                break
        if any(not (self.asserted[node] <= self.licensed[node]) for node in selected):
            raise ValueError('A licensed mask lost an asserted positive')

    def entry(self, node):
        asserted, licensed = self.asserted[node], self.licensed[node]
        return {'query': node, 'pattern': shape(node), 'asserted_answers': sorted(asserted),
                'licensed_mask': sorted(licensed), 'eligible_unknown_count': len(self.classes - licensed),
                'additional_filter_counts': {rule: len(values[node]) for rule, values in self.rule_additions.items()},
                'licensed_rule_answers': {rule: sorted(values[node]) for rule, values in self.rule_additions.items()},
                'mask_scope': 'selected query/subtree keys; no synthesized query universe',
                'provenance': self.provenance[node]}
