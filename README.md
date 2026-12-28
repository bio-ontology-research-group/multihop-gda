# Multihop-GDA

Multihop-GDA formulates gene prioritization for unseen disease phenotype profiles
as multihop conjunctive query answering. QueryProjector translates ontology axioms
into query supervision. ComplEx pretraining supplies entity and relation embeddings;
a CLMPT query model combines phenotype constraints through a shared latent disease
state and ranks candidate genes. A supporting variant-prioritization evaluation
combines gene scores with pathogenicity evidence in patient-specific candidate lists.

## Reproduce the current study

Start with the [Multihop-GDA reproduction guide](docs/multihop-reproduction.md).
It separates input preparation, pretraining, query training, frozen-score evaluation
and optional diagnostic studies. The [repository audit](docs/repository-audit.md)
records the checks performed and remaining release dependencies.

This checkout contains implementations and protocol definitions. A fresh clone
alone is **not sufficient to reproduce the current paper's numerical results**:
prepared data, admitted production protocols, selected weights, score matrices
and some external source dependencies must also be obtained. Do not replace
frozen inputs with current provider downloads or derive settings from TEST results.

| Component | Implementation and instructions |
|---|---|
| Ontology axiom projection | [QueryProjector](code/projector/QUERY_PROJECTOR.md) and [existing-fold export](code/projector/EXISTING_FOLD_EXPORT.md) |
| Gene-prioritization inputs | [Fold and modality preparation](code/clmpt_suite/data/README.md) |
| ComplEx initialization | [Pretraining worker](code/clmpt_suite/pretrain/README.md) |
| Multihop query learning | [Query worker](code/clmpt_suite/query/README.md) |
| Frozen recipe and production execution | [Suite](code/clmpt_suite/README.md) and [production operations](code/clmpt_suite/production_ops/README.md) |
| Variant-prioritization transfer | [Patient-query workflow](code/embedpvp_transfer/README.md) |
| Variant baselines and score fusion | [Baseline and aggregation guide](code/embedpvp_baselines/README.md) |
| Earlier query-model diagnostics | [Compositional study](docs/compositional-gda.md) |
| Alternative KG representations | [Backbone diagnostics](code/kg_backbone_pilot/README.md) |

Use separate environments for CLMPT and the legacy baseline stack. CLMPT's
pinned core dependencies are in [requirements-clmpt.txt](requirements-clmpt.txt).
The root [requirements.txt](requirements.txt) belongs to the earlier baseline
stack and is not a replacement for the CLMPT environment.

## Repository layout

- `code/`: training, projection, analysis and retained experiment workers.
- `docs/`: workflows, input requirements and reproduction limits.
- `tests/`: software regression checks; passing these does not reproduce full training.
- `reproducibility/`: earlier study's release manifests and verification records.
- `manuscript/`: earlier PhenoQuery manuscript snapshot, not the current manuscript.
- `paper/`: the current manuscript's separate, locally maintained Overleaf checkout;
  it is not included in this Git repository.

Frozen workers and their copies are retained because configurations bind source
hashes. Changing or consolidating them would invalidate existing run identities.
Site-specific controllers are execution records, not portable quick-start commands.

## Earlier study

The [archived PhenoQuery overview](docs/archive/phenoquery-readme.md) and its
[reproduction guide](docs/reproduction.md) retain the earlier ULTRA/UltraQuery,
embedding-baseline and bias-analysis workflows. Their result tables and test
counts must not be presented as verification of the current Multihop-GDA study.

Record the code revision, input hashes, protocol, selected checkpoint and score
transformation for each result. Preserve predictions so metrics can be recomputed.
