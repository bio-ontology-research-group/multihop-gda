# Shared uPheno queries and existing clinical folds

This is the current export contract. **No new ontology or clinical split is created.**

`data/query-bank-20261112/upheno-shared-existing-folds-v1/COMPLETE.json` binds the corrected output. It reuses the completed real Scala `QueryProjector` uPheno projection. The old attempted 80/10/10 ontology partition is explicitly superseded by `data/query-bank-20261112/SPLIT_ATTEMPT_SUPERSEDED.json`; never consume its `train.json`, `validation.json`, `test.json` or split membership.

## Ontology background

All 145,139 selected 1p/pip/ppip ontology queries are **shared TRAIN background in every fold**. All 152,570 supported canonical groups and their asserted answers/original AST provenance remain in the common Scala projection. `shared-ontology-train.json` pins the all-group and filter-only files by path and digest. No Scala projection rerun or artificial ontology holdout is needed.

The shared ontology query/answer symbols were checked not to contain any clinical validation/test disease identities in each fold. This is known-ontology auxiliary supervision, not unseen ontology fact inference.

## Clinical supervision

Source: `data/reproduction-20261102/collections/inputs-20261028-v1/benchmark/data/fold{0..9}/{training.tsv,validation.tsv,test.tsv,profiles.json}`. The corresponding EQ copies were checked byte-identical for all forty source files. Missing requested partitions are reported rather than invented.

Each source disease case receives the explicit clinical AST:

`P(associated_with, I(P(has_symptom, HP_1), ..., P(has_symptom, HP_k)))`.

P uses the projector's preimage convention: this represents one **shared existential disease** satisfying all phenotype branches, followed by gene retrieval. AST roles are direct; inverse traversal belongs to the backend. It is not independent per-HP paths/BMA. The clinical AST is constructed from the approved mapping and original TSV supervision; it is not claimed to have been extracted as an asserted OWL axiom by the Scala parser.

Every source TSV row has a retained source hash/row index/row ID/gene. Each validation/test disease remains a separate metric case, with its original labels. `train-profile-groups.json` additionally merges identical TRAIN profile inputs with TRAIN-only positive unions; it never imports validation/test labels. Source profile order and duplicate occurrences are retained alongside canonical keys.

Identical profile inputs can occur across the original partitions. `cross-split-profile-overlap.json` reports them; nothing is reassigned or removed. Fold0 has 14 TRAIN/validation, 9 TRAIN/test and 3 validation/test shared canonical profile inputs.

## Reproduce the corrected export and data audit

```bash
python3 code/projector/export_existing_folds.py \
  --common data/query-bank-20261112/upheno-scala-fold0-s0-v1 \
  --fold-root data/reproduction-20261102/collections/inputs-20261028-v1/benchmark/data \
  --equivalent-copy-root data/reproduction-20261102/collections/inputs-20261028-v1/eq/data \
  --output data/query-bank-20261112/FRESH_NAME

python3 code/projector/audit_existing_fold_bank.py \
  --bank data/query-bank-20261112/FRESH_NAME \
  --fold-root data/reproduction-20261102/collections/inputs-20261028-v1/benchmark/data \
  --output data/query-bank-20261112/FRESH_AUDIT.json
```

These are CPU projection/export/data-audit operations, not software tests or model training. They refuse existing output names.

## Vocabulary boundary

The ontology bank has 49 class IRIs (46 GO, 3 CL) and 7 relation IRIs missing from the existing prepared fold0 vocabulary. Full names and inverse-role coverage are in `ontology-coverage.json`; no queries were dropped and no embeddings were invented. Clinical coverage is independently reported against each actual fold's vocabulary by `existing-fold-audit.json`.

Status: **IRI bank ready; CLMPT numeric adapter and missing-vocabulary policy pending**. No training or GPU allocation is implied.

## Training-job cache boundary

The persisted bank is an immutable cache reused across seeds, configurations and both training stages after checking its source/input/output hashes. Training jobs must **not** invoke QueryProjector, OWLAPI, JPype or reload/reproject uPheno. Numeric training adapters consume the saved bank once during explicit preparation; runtime code loads the frozen numeric artifact and samples batches only. A changed projector, ontology, vocabulary or preparation policy requires a new named artifact and scientific identity, never in-place regeneration.
