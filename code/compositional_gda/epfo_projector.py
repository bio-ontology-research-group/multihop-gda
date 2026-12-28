"""Project explicit RDF/XML class axioms into the conjunctive EPFO fragment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from compositional_gda.axiom_extract import extract, OWL, RDF
from compositional_gda.axiom_queries import canonical, key, shape, SEMANTICS
from compositional_gda.common import canonical_sha, sha, write_json

IS_A = 'http://subclassof'
FIRST = {'P(Anchor)', 'P(I(Anchor,P(Anchor)))', 'P(I(Anchor,P(Anchor),P(Anchor)))'}


def ast(node):
    """Render a canonical key as the existing public AST representation."""
    if node[0] == 'a':
        return {'op': 'Anchor', 'iri': node[1]}
    if node[0] == 'p':
        return {'op': 'P', 'role': node[1], 'child': ast(node[2])}
    return {'op': 'I', 'children': [ast(child) for child in node[1]]}


class EPFOProjector:
    """Export Anchor/P/I only; union and full EPFO support are not implemented."""

    def project(self, ontologies, output, source_prefixes=(), exclude_prefixes=()):
        """Group all collected asserted answers; source prefixes filter answers; exclusions filter complete axiom signatures."""
        begun = time.monotonic()
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        extract(ontologies, output / 'extraction')
        import json
        facts = json.loads((output / 'extraction/axioms.json').read_text())
        groups, excluded = {}, Counter()
        for record in facts['records']:
            answer = record['answer']
            node = canonical(record['query'])
            def names(part):
                if part[0] == 'a':
                    return [part[1]]
                if part[0] == 'p':
                    return [part[1]] + names(part[2])
                return [name for child in part[1] for name in names(child)]
            if source_prefixes and not any(answer.startswith(p) for p in source_prefixes):
                excluded['source_prefix'] += 1
                continue
            if any(name.startswith(p) for name in [answer] + names(node) for p in exclude_prefixes):
                excluded['excluded_signature_prefix'] += 1
                continue
            taxonomy = node[0] == 'a' and record['source']['kind'] == 'subClassOf'
            if taxonomy:
                node = ('p', IS_A, node)
            ident = canonical_sha(node)
            if ident not in groups:
                groups[ident] = {'id': ident, 'query': ast(node), 'pattern': shape(node),
                                 'asserted_answers': set(), 'provenance_record_ids': [],
                                 'origin_counts': Counter()}
            group = groups[ident]
            group['asserted_answers'].add(answer)
            group['provenance_record_ids'].append(record['id'])
            group['origin_counts']['taxonomy_is_a' if taxonomy else 'ontology_expression'] += 1
        inventory = defaultdict(lambda: Counter())
        rows = []
        for ident in sorted(groups):
            row = groups[ident]
            row['asserted_answers'] = sorted(row['asserted_answers'])
            row['origin_counts'] = dict(row['origin_counts'])
            inventory[row['pattern']].update({'unique_queries': 1,
                                             'asserted_query_answer_pairs': len(row['asserted_answers']),
                                             'axiom_occurrences': len(row['provenance_record_ids'])})
            rows.append(row)
        imports = []
        for source in facts['inputs']:
            for event, element in ET.iterparse(source['path'], events=('end',)):
                if element.tag == OWL + 'imports':
                    imports.append({'source': source['path'], 'iri': element.get(RDF + 'resource')})
                element.clear()
            if sha(source['path']) != source['sha256']:
                raise ValueError('Ontology changed during projection')
        metadata = {'format': 'EPFOProjector-conjunctive-v1', 'fragment': ['Anchor', 'P', 'I'],
                    'initial_fragment': 'conjunctive-existential', 'full_EPFO': False, 'union_supported': False, 'imports_followed': False,
                    'declared_imports': imports, 'inputs': facts['inputs'],
                    'source_prefixes': list(source_prefixes), 'exclude_signature_prefixes': list(exclude_prefixes),
                    'excluded_records': dict(excluded), 'extraction_counts': facts['counts'],
                    'semantics': {**SEMANTICS, 'supported': 'all extracted recursive Anchor/P/I shapes; no depth/arity cap',
                                  'P': 'ontology preimage: P(r,B) answers A asserted below some r B; graph traversal uses inverse r',
                                  'taxonomy': 'top-level A subclass B becomes P(http://subclassof,Anchor(B)) answering A; inverse-is_a traversal',
                                  'nested_anchors': 'unchanged; no inserted reflexivity or subclass closure',
                                  'clinical_labels': 'not loaded; ontology-only asserted class answers'},
                    'answer_policy': 'all collected asserted answers, not complete entailment; unknown classes are not proved false',
                    'mask_policy': 'retain all query groups plus extraction hierarchy/equivalence facts for downstream licensed masks',
                    'patterns': dict(sorted(inventory.items())), 'queries': len(rows),
                    'selected_queries': sum(row['pattern'] in FIRST for row in rows),
                    'elapsed_seconds': time.monotonic() - begun}
        write_json(output / 'queries.json', {'metadata': metadata, 'queries': rows})
        write_json(output / 'inventory.json', metadata)
        write_json(output / 'curriculum.json', {'selection': 'all queries in first 1p/pip/ppip patterns; no sample cap',
                                               'patterns': sorted(FIRST),
                                               'query_ids': [row['id'] for row in rows if row['pattern'] in FIRST],
                                               'queries_file': 'queries.json'})
        sources = {name: sha(Path(__file__).parent / name) for name in
                   ('epfo_projector.py', 'axiom_extract.py', 'axiom_queries.py', 'common.py')}
        files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*')) if path.is_file()}
        write_json(output / 'COMPLETE.json', {'status': 'complete', 'files': files,
                                             'source_sha256': sources, 'inputs': facts['inputs']})
        return metadata


def main():
    """Run a fresh projection, refusing to overwrite any existing output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ontology', action='append', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source-prefix', action='append', default=[])
    parser.add_argument('--exclude-prefix', action='append', default=[])
    args = parser.parse_args()
    result = EPFOProjector().project(args.ontology, args.output, args.source_prefix, args.exclude_prefix)
    print({name: result[name] for name in ('queries', 'selected_queries', 'patterns', 'elapsed_seconds')}, flush=True)


if __name__ == '__main__':
    main()
