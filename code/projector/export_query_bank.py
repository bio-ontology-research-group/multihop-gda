"""Export the compiled Scala QueryProjector to an IRI bank and whole-query splits."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compositional_gda.axiom_queries import canonical, key
from compositional_gda.common import sha, write_json

SELECTED = {'P(Anchor)', 'P(I(Anchor,P(Anchor)))', 'P(I(Anchor,P(Anchor),P(Anchor)))'}


def expression(value):
    """Serialize public Scala getters without parsing ontology expressions in Python."""
    op = str(value.getOperator())
    if op == 'Anchor':
        return {'op': op, 'iri': str(value.getIRI())}
    children = [expression(child) for child in value.getChildren()]
    if op == 'P':
        return {'op': op, 'role': str(value.getIRI()), 'child': children[0]}
    return {'op': op, 'children': children}


def symbols(node):
    if node['op'] == 'Anchor':
        return {node['iri']}, set()
    if node['op'] == 'P':
        classes, roles = symbols(node['child'])
        return classes, roles | {node['role']}
    classes, roles = set(), set()
    for child in node['children']:
        a, b = symbols(child)
        classes.update(a)
        roles.update(b)
    return classes, roles


def main():
    """Run a pinned JVM projection and export immutable split/provenance receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ontology', required=True)
    parser.add_argument('--ontology-sha256', required=True)
    parser.add_argument('--jar', required=True)
    parser.add_argument('--mowl-lib', required=True)
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--adjacent', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    begun = time.monotonic()
    ontology, jar, prepared, adjacent, output = map(Path, (args.ontology, args.jar, args.prepared, args.adjacent, args.output))
    if output.exists():
        raise FileExistsError(output)
    assert sha(ontology) == args.ontology_sha256
    jar_receipt = json.loads((jar.parent / 'JAR_RECEIPT.json').read_text())
    assert sha(jar) == jar_receipt['jar_sha256']
    scala = Path(__file__).parent / 'src/main/scala/org/mowl/Projectors/QueryProjector.scala'
    assert sha(scala) == jar_receipt['source_sha256']
    declared_imports = []
    for event, node in ET.iterparse(ontology, events=('end',)):
        if node.tag == '{http://www.w3.org/2002/07/owl#}imports':
            declared_imports.append(node.get('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource'))
        node.clear()
    if declared_imports:
        raise ValueError('Declared imports require explicit offline mappings; no network loading permitted: ' + str(declared_imports))
    inputs = {str(ontology.resolve()): sha(ontology), str(jar.resolve()): sha(jar)}
    disease_sets = {}
    for split, name in [('train', 'training.tsv'), ('validation', 'validation.tsv'), ('test', 'test.tsv')]:
        path = prepared / name
        inputs[str(path.resolve())] = sha(path)
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        disease_sets[split] = {row['Disease'] for row in rows}
    assert not disease_sets['train'] & (disease_sets['validation'] | disease_sets['test'])
    heldout = disease_sets['validation'] | disease_sets['test']
    for name in ('identity.json', 'vocabulary.json', 'profiles.json', 'candidates.txt'):
        inputs[str((prepared / name).resolve())] = sha(prepared / name)
    for name in ('COMPLETE.json', 'vocabulary.json', 'train-profiles.json'):
        inputs[str((adjacent / name).resolve())] = sha(adjacent / name)
    vocab = json.loads((adjacent / 'vocabulary.json').read_text())
    old_vocab = json.loads((prepared / 'vocabulary.json').read_text())
    assert vocab['entities'] == old_vocab['entities']
    import jpype
    libs = sorted(Path(args.mowl_lib).glob('*.jar'))
    assert libs
    output.mkdir(parents=True)
    jpype.startJVM(jpype.getDefaultJVMPath(), '-Xmx10g', classpath=[str(jar.resolve())] + [str(p.resolve()) for p in libs], convertStrings=True)
    J = jpype.JClass
    manager = J('org.semanticweb.owlapi.apibinding.OWLManager').createOWLOntologyManager()
    model = manager.loadOntologyFromOntologyDocument(J('java.io.File')(str(ontology.resolve())))
    ArrayList = J('java.util.ArrayList')
    exclude = ArrayList()
    for name in sorted(heldout):
        exclude.add(name)
    projection_started = time.monotonic()
    result = J('org.mowl.Projectors.QueryProjector')().project(model, J('org.semanticweb.owlapi.model.parameters.Imports').EXCLUDED, ArrayList(), exclude)
    projection_seconds = time.monotonic() - projection_started
    parent = {}
    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    for axiom in model.getAxioms():
        if str(axiom.getAxiomType().getName()) == 'EquivalentClasses':
            signature = [str(e.getIRI()) for e in axiom.getSignature()]
            if any(name.startswith(prefix) for name in signature for prefix in heldout):
                continue
            names = sorted(str(e.asOWLClass().getIRI()) for e in axiom.getClassExpressions() if not e.isAnonymous())
            for name in names[1:]:
                union(names[0], name)
    aliases = defaultdict(list)
    for name in parent:
        aliases[find(name)].append(name)
    aliases = {name: sorted(values) for name, values in aliases.items() if len(values) > 1}
    def fingerprint(node):
        op = node['op']
        if op == 'Anchor':
            return {'op': op, 'iri': find(node['iri']) if node['iri'] in parent else node['iri']}
        if op == 'P':
            return {'op': op, 'role': node['role'], 'child': fingerprint(node['child'])}
        return {'op': op, 'children': [fingerprint(child) for child in node['children']]}
    membership, buckets = {}, defaultdict(list)
    all_classes, all_roles = set(), set()
    pair_counts = Counter()
    all_group_count = 0
    with (output / 'all-queries.jsonl').open('w') as full, (output / 'filter-only-positives.jsonl').open('w') as filters:
        for group in result.getGroups():
            query = expression(group.getQuery())
            classes, roles = symbols(query)
            answers = sorted(str(x) for x in group.getAssertedAnswers())
            assert not heldout & (classes | set(answers))
            all_classes.update(classes | set(answers))
            all_roles.update(roles)
            ident = hashlib.sha256(str(group.getKey()).encode()).hexdigest()
            row = {'id': ident, 'scala_key': str(group.getKey()), 'pattern': str(group.getPattern()), 'query': query,
                   'asserted_answers': answers, 'provenance': []}
            for provenance in group.getProvenance():
                row['provenance'].append({'ontology_id': str(provenance.getOntologyID()), 'ontology_iri': str(provenance.getOntologyIRI()),
                    'document_iri': str(provenance.getDocumentIRI()), 'axiom': str(provenance.getAxiom()),
                    'answer': str(provenance.getAnswerIRI()), 'original_ast': expression(provenance.getOriginalExpression()),
                    'top_level_taxonomy': bool(provenance.isTopLevelTaxonomy())})
            full.write(json.dumps(row, sort_keys=True) + '\n')
            filters.write(json.dumps({'id': ident, 'asserted_answers': answers, 'use': 'filter-only; never optimizer labels across splits'}, sort_keys=True) + '\n')
            all_group_count += 1
            if row['pattern'] in SELECTED:
                alias_key = key(canonical(fingerprint(query)))
                buckets[alias_key].append({'id': ident, 'pattern': row['pattern'], 'answers': len(answers)})
                pair_counts[row['pattern']] += len(answers)
    strata = defaultdict(list)
    for alias_key, members in buckets.items():
        strata[tuple(sorted({row['pattern'] for row in members}))].append(alias_key)
    rng = random.Random(0)
    for stratum in sorted(strata):
        keys = sorted(strata[stratum])
        rng.shuffle(keys)
        n = len(keys)
        first, second = round(.8 * n), round(.9 * n)
        for index, alias_key in enumerate(keys):
            split = 'train' if index < first else ('validation' if index < second else 'test')
            for row in buckets[alias_key]:
                membership[row['id']] = split
    split_counts = defaultdict(Counter)
    selected = {split: [] for split in ('train', 'validation', 'test')}
    for members in buckets.values():
        for row in members:
            split = membership[row['id']]
            selected[split].append(row['id'])
            split_counts[split][row['pattern']] += 1
    for split, ids in selected.items():
        write_json(output / (split + '.json'), {'split': split, 'query_ids': sorted(ids), 'answers': 'resolve from all-queries.jsonl; optimizer uses train IDs only'})
    write_json(output / 'split-membership.json', dict(sorted(membership.items())))
    write_json(output / 'named-equivalence-aliases.json', aliases)
    write_json(output / 'clinical-train-profiles.json', json.loads((adjacent / 'train-profiles.json').read_text()))
    missing_classes = sorted(all_classes - vocab['entities'].keys())
    missing_roles = sorted(all_roles - vocab['relations'].keys())
    role_coverage = {role: {'forward_id': vocab['relations'].get(role), 'preimage_traversal_id': vocab['relations'].get('inverse:' + role)} for role in sorted(all_roles)}
    candidates = set((prepared / 'candidates.txt').read_text().splitlines())
    coverage = {'class_symbols': len(all_classes), 'missing_class_count': len(missing_classes), 'missing_classes': missing_classes,
                'role_symbols': len(all_roles), 'missing_role_count': len(missing_roles), 'missing_roles': missing_roles,
                'role_mapping': role_coverage, 'gene_candidates': len(candidates), 'missing_gene_candidates': sorted(candidates - vocab['entities'].keys()),
                'entity_id_mapping_equal_prepared': True, 'numeric_adapter_ready': False, 'policy': 'no embeddings invented, no missing-vocabulary queries dropped'}
    write_json(output / 'coverage.json', coverage)
    inventory = [{'pattern': str(p.getPattern()), 'unique_queries': int(p.getUniqueQueryCount()), 'asserted_query_answer_pairs': int(p.getAssertedQueryAnswerCount()), 'axiom_answer_occurrences': int(p.getAxiomOccurrenceCount())} for p in result.getPatternInventory()]
    metadata = {'status': 'IRI_bank_ready', 'projector': 'Scala QueryProjector', 'source_sha256': sha(scala), 'jar_sha256': sha(jar),
                'imports': 'EXCLUDED; declared imports preflight rejected to prevent network', 'declared_imports': declared_imports,
                'inputs': inputs, 'full_group_count': all_group_count, 'inventory': inventory,
                'scala_counts': {str(e.getKey()): int(e.getValue()) for e in result.getCounts().entrySet()},
                'selected_patterns': sorted(SELECTED), 'selected_query_count': len(membership), 'split_counts': {s: dict(c) for s, c in split_counts.items()},
                'split_policy': 'whole canonical queries, named-equivalence-normalized fingerprints kept together, pattern stratified 80/10/10 seed0; rounding at alias-component level',
                'split_seed': 0, 'ratios': {s: len(ids) / max(1, len(membership)) for s, ids in selected.items()},
                'named_equivalence_components': len(aliases), 'heldout_disease_count': len(heldout), 'heldout_disease_leaks': 0,
                'clinical_train_profile_count': len(json.loads((adjacent / 'train-profiles.json').read_text())),
                'claim': 'unseen canonical query generalization on known ontology; not held-out-fact inference because KG can contain ontology axioms',
                'answer_semantics': str(result.getAnswerSemantics()), 'preimage_semantics': str(result.getProjectionSemantics()),
                'projection_seconds': projection_seconds, 'elapsed_seconds_before_hashing': time.monotonic() - begun,
                'ready': 'IRI bank only; CLMPT numeric adapter and missing vocabulary resolution pending',
                'source_hashes': {'export_query_bank.py': sha(__file__), 'axiom_queries.py': sha(Path(__file__).parents[1] / 'compositional_gda/axiom_queries.py')},
                'dependency_jars': {str(p.resolve()): sha(p) for p in libs}}
    write_json(output / 'inventory.json', metadata)
    for name, expected in inputs.items():
        assert sha(name) == expected
    files = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output / 'COMPLETE.json', {'status': 'IRI_bank_ready', 'files': files, 'source_hashes': metadata['source_hashes'], 'scala_source_sha256': sha(scala), 'jar_sha256': sha(jar), 'elapsed_seconds': time.monotonic() - begun})
    print(json.dumps({k: metadata[k] for k in ('full_group_count', 'selected_query_count', 'split_counts', 'projection_seconds', 'ready')}), flush=True)


if __name__ == '__main__':
    main()
