# QueryProjector: ontology axioms to recursive queries

`org.mowl.Projectors.QueryProjector` is a standalone Scala/OWLAPI query compiler, not an `AbstractProjector` graph-triple implementation. The initial fragment is **conjunctive-existential**: named anchors, existential restriction P and intersection I. Union, negation, universals, cardinalities and anonymous/inverse role expressions are unsupported and counted explicitly. No reasoner is invoked.

## Java / JPype API

```java
QueryProjector projector = new QueryProjector();
QueryProjectorResult result = projector.project(
    ontology, Imports.EXCLUDED,
    java.util.Collections.emptyList(),
    java.util.Collections.emptyList());
```

The two lists are inclusion and exclusion **full entity-signature IRI prefixes**, respectively. Empty inclusion includes all signatures; any matching inclusion prefix admits an axiom. Any exclusion match vetoes the whole axiom. Both class and role entities are checked. To exclude exact held-out disease IRIs, pass them as exclusions (prefix semantics can also exclude longer IRIs). The caller must supply the correct TRAIN-only ontology/annotations and explicit split restrictions; the projector does not load clinical labels or infer a benchmark split.

Use `Imports.INCLUDED` to process the already loaded imports closure. `EXCLUDED` processes only the supplied ontology. This API does not itself fetch missing imports. `getDeclaredImports()` records declarations in the processed ontologies; declarations alone do not prove that imported documents loaded successfully. Caller loading/missing-import policy and input document hashes belong in the integration manifest.

Public result getters:

- `getGroups()`: all supported canonical queries, never a sampled subset.
- Group `getQuery()`, `getKey()`, `getPattern()`, `getAssertedAnswers()`, `getProvenance()`.
- Expression `getOperator()`, `getIRI()` (anchor IRI or P role), `getChildren()`, `getKey()`, `getPattern()`.
- Provenance `getOntologyID()` (OWLAPI rendering), `getOntologyIRI()` (empty for anonymous ontologies), `getDocumentIRI()`, `getAxiom()`, `getAnswerIRI()`, `getOriginalExpression()`, `isTopLevelTaxonomy()`.
- `getPatternInventory()`: per-pattern unique-query, unique asserted query–answer and axiom–answer occurrence counts.
- `getCounts()`: explicit skipped axiom/expression reasons, prefix exclusions and collected totals.

Collections are Java lists/maps. Pattern strings sort child pattern strings lexicographically independently of role/anchor IRIs (Anchor before I before P), while stable length-delimited keys retain role/anchor identities. Canonical intersections flatten nested intersections associatively within I only (never across P), sort/deduplicate children and collapse singleton intersections; provenance preserves the expression operand sequence emitted by OWLAPI, not an asserted RDF/insertion ordering guarantee. Original axiom renderings are retained.

## Answer semantics and direction

For named-left `A SubClassOf some r B`, `P(r,B)` has asserted answer A. P is **preimage**, so a graph adapter traverses inverse-r from B. It must not invert the AST role and then apply preimage a second time.

Top-level named `A SubClassOf B` becomes `P(http://subclassof,Anchor(B))`, answering A. Nested anchors are unchanged; no reflexivity/closure is inserted. N-ary `EquivalentClasses` is processed exhaustively: each named member is an answer to every other supported member. Named-to-named equivalence therefore emits both taxonomy 1p directions rather than filter-only facts. Anonymous subclass left sides and equivalences without a named answer are counted, not silently admitted.

All asserted answers for each canonical input are merged across processed ontologies. These are complete **collected asserted labels**, not complete entailed truth. Downstream training must retain all known-positive groups and separately declare any sound consequence masks; unknown classes are not proved negatives. This compiler does not create materialized gene–phenotype edges.

Curriculum selection is a downstream step, not hardcoded in the compiler: inventory every supported pattern, then select e.g. all 1p/pip/ppip queries while retaining all groups for masks. New Scala counts need not match the earlier Python XML prototype: OWLAPI expression/import handling and exhaustive named-equivalence taxonomy are explicitly different. The Python prototype and historical recovery files remain unchanged.

## Local compile only

The current local mOWL build uses Scala 2.11.12 / OWLAPI 4.5.22. Dependencies were already cached; no installation, network download or tests are needed. Reproduce from the repository root after setting `MOWL_LIB_DIR` to your existing mOWL `lib` directory. Choose a fresh classes directory (change the example name if it already exists):

```python
from pathlib import Path
import os
import subprocess
cache = Path.home() / '.cache/coursier/v1/https/repo1.maven.org/maven2/org/scala-lang'
compiler = [str(next((cache / name / '2.11.12').glob('*.jar')))
            for name in ('scala-compiler', 'scala-library', 'scala-reflect')]
lib_dir = Path(os.environ['MOWL_LIB_DIR'])
libs = ':'.join(str(p) for p in sorted(lib_dir.glob('*.jar')))
if not libs:
    raise RuntimeError('MOWL_LIB_DIR must contain the local mOWL dependency jars')
out = Path('build/query-projector-local/classes')
out.mkdir(parents=True, exist_ok=False)
subprocess.run(['java', '-Dscala.usejavacp=true', '-cp', ':'.join(compiler),
                'scala.tools.nsc.Main', '-classpath', libs, '-d', str(out),
                'code/projector/src/main/scala/org/mowl/Projectors/QueryProjector.scala'],
               check=True)
```

For later mOWL integration, compile this source in the gateway alongside its existing Scala/OWLAPI dependencies and expose this standalone result API through JPype. No existing mOWL source or jar is modified by this implementation.

## Normalization and provenance details

The expression body is canonicalized before top-level taxonomy conversion. Thus an intersection collapsing to one named anchor receives the same taxonomy 1p normalization as that anchor. Taxonomy 1p and an explicitly identical existential query intentionally share one key and merged answers, with distinct origins retained. Nested I associativity is normalized without moving children across a P boundary.

Owner processing is sorted by document IRI, then named ontology IRI; anonymous ontology-ID counters do not determine order. `getOntologyID()` is observational OWLAPI metadata and can be session-local. Reproducible provenance requires callers to provide persistent input/document IRIs and preserve input bytes/manifests; this implementation does not promise a content hash for ontology objects.

`axioms_seen`, prefix exclusions and unsupported axiom-type counts use axiom units. `collected_axiom_answer_occurrences` and unsupported-expression counts use named-answer/body attempts; one n-ary equivalence may contribute several attempts. Anonymous subclass-left and equivalence-without-named-answer counts use axiom units. Inventory occurrence counts count successful answer/body attempts, not distinct axioms or unique answers.

`owl:Thing` and `owl:Nothing` remain ordinary named class IRIs in this asserted class-subsumption retrieval task. They are not interpreted as nonempty instance-answer sets, and no extra top/bottom reasoning or implicit answers are added.
