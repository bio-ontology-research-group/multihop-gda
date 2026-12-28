"""Stream explicit named-left RDF/XML ontology axioms with source provenance."""
import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

from compositional_gda.common import canonical_sha, sha, write_json
from compositional_gda.axiom_queries import canonical, key, subtrees

RDF = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
OWL = '{http://www.w3.org/2002/07/owl#}'
RDFS = '{http://www.w3.org/2000/01/rdf-schema#}'


def expression(node):
    if node.tag in (OWL + x for x in ('unionOf', 'complementOf', 'oneOf', 'allValuesFrom')):
        raise ValueError('unsupported connective')
    name = node.get(RDF + 'resource') or node.get(RDF + 'about')
    if name:
        return {'op': 'Anchor', 'iri': name}
    if node.tag == OWL + 'Restriction':
        role = node.find(OWL + 'onProperty')
        filler = node.find(OWL + 'someValuesFrom')
        if role is None or filler is None or not role.get(RDF + 'resource'):
            raise ValueError('unsupported restriction or inverse/anonymous role')
        return {'op': 'P', 'role': role.get(RDF + 'resource'), 'child': expression(filler)}
    intersection = node.find(OWL + 'intersectionOf')
    if intersection is not None:
        if intersection.get(RDF + 'parseType') != 'Collection':
            raise ValueError('unsupported RDF list encoding')
        return {'op': 'I', 'children': [expression(child) for child in intersection]}
    children = list(node)
    if len(children) == 1:
        return expression(children[0])
    raise ValueError('unsupported anonymous class expression')


def extract(paths, output):
    """Record direct XML axioms, without claiming historical OWLAPI/import equivalence."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    records, classes, subclass, equivalents = [], set(), set(), set()
    counts, inputs = Counter(), []
    for raw in paths:
        path = Path(raw).resolve()
        before = sha(path)
        depth = 0
        for event, node in ET.iterparse(path, events=('start', 'end')):
            if event == 'start':
                depth += 1
                continue
            if depth == 2:
                name = node.get(RDF + 'about')
                if node.tag == OWL + 'Class' and name:
                    classes.add(name)
                    counts['named_class_serializations'] += 1
                    for child in node:
                        if child.tag not in (RDFS + 'subClassOf', OWL + 'equivalentClass'):
                            continue
                        kind = child.tag.rsplit('}', 1)[-1]
                        try:
                            ordered = expression(child)
                            query = canonical(ordered)
                        except ValueError as error:
                            counts['skipped:' + str(error)] += 1
                            continue
                        classes.update(part[1] for part in subtrees(query) if part[0] == 'a')
                        if kind == 'equivalentClass' and query[0] == 'a':
                            equivalents.add(tuple(sorted((name, query[1]))))
                            counts['named_equivalence_filter_edges'] += 1
                            continue
                        if kind == 'subClassOf' and query[0] == 'a':
                            subclass.add((name, query[1]))
                        source = {'path': str(path), 'sha256': before, 'kind': kind,
                                  'class_serialization': counts['named_class_serializations']}
                        record = {'answer': name, 'query': ordered, 'source': source,
                                  'id': canonical_sha({'answer': name, 'query': ordered, 'source': source})}
                        records.append(record)
                        counts['collected_asserted_records'] += 1
                node.clear()
            depth -= 1
        if sha(path) != before:
            raise ValueError('Ontology bytes changed during extraction')
        inputs.append({'path': str(path), 'sha256': before})
    output.mkdir(parents=True)
    payload = {'format': 'explicit-XML-class-axioms-v1', 'inputs': inputs, 'classes': sorted(classes),
               'subclass_edges': sorted(subclass), 'equivalences': sorted(equivalents), 'records': records,
               'counts': dict(counts), 'source_sha256': sha(__file__),
               'scope': 'Explicit named-left class XML serialization, imports not followed; no reasoner or historical OWLAPI compiler equivalence claim'}
    write_json(output / 'axioms.json', payload)
    write_json(output / 'COMPLETE.json', {'files': {'axioms.json': sha(output / 'axioms.json')},
               'inputs': inputs, 'source_sha256': sha(__file__)})
    print({'records': len(records), 'classes': len(classes), 'output': str(output)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ontology', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    extract(args.ontology, args.output)
