# Reproducing Multihop-GDA

Run commands from the repository root unless a guide explicitly changes directory.
Use fresh output directories. Keep each original run's source revision, protocol,
input manifests and environment; do not run a frozen configuration against edited
workers or disable its identity checks.

## Environments

| Stage | Dependencies | Scope |
|---|---|---|
| ComplEx and CLMPT | Python 3.11, `requirements-clmpt.txt`, suitable PyTorch CUDA driver | Gene and patient-query workers |
| Early query-model diagnostics | `requirements-compositional.txt` | TransE-path, Q2B, BetaE and GeometrE diagnostics; separate NumPy version |
| Learned legacy baselines | `requirements.txt` | Includes PyKEEN, pandas and the original baseline stack; not the CLMPT environment |
| Ontology query compilation | JDK, Scala 2.11.12 and compatible OWLAPI 4.5.22 dependency jars | See the QueryProjector guide |
| Semantic similarity | Groovy/JDK and the dependencies pinned by the Groovy drivers | Includes `slib-sml` 0.9.1; distinct from CLMPT |
| Native PHIVE/HiPhive replay | Retained EmbedPVP2 scoring adapter, Exomiser resources and its recorded JVM environment | External dependency, not supplied by a Python requirements file |

For CLMPT:

```bash
python3.11 -m venv .venv-clmpt
.venv-clmpt/bin/python -m pip install -r requirements-clmpt.txt
.venv-clmpt/bin/python -m pip check
```

Use the CUDA build appropriate to the recorded run and hardware. Matching these
two Python dependency pins alone does not establish bitwise GPU reproduction.

The workers load four source-pinned upstream files named `official-clmpt.py`,
`official-complex.py`, `official-transformer.py` and `official-training.py` from
an adjacent `references/` directory. Obtain the exact source snapshot separately;
compare SHA-256 values with the worker's protocol before use. Reference files
are excluded from version control; redistribution permission is not established
by this repository. Do not substitute the latest upstream checkout.

## Required artifact handoff

| Artifact | Required identity or contents |
|---|---|
| Prepared clinical data | Original TRAIN/validation/TEST partitions, profiles, candidate order and manifests |
| Ontology query bank | Queries, complete collected positive answers, represented class pool and `COMPLETE.json` |
| Modality graph | Triples, vocabulary, gene order, retained fallback annotations and graph `COMPLETE.json` |
| Production protocol | Frozen recipe, admitted graph/bank hashes, worker/reference hashes and checkpoint-selection rule |
| Selected models | ComplEx initializer and raw/calibrated query-head exports with selection receipts |
| Evaluation inputs | Full raw scores, calibration-reference scores, case/target identities and candidate sets |
| Variant inputs | Original patient candidate variants, gene mappings, CADD components and missing-target indicators |
| Native aggregation | Exact external adapter sources, Exomiser resources, configs and native runtime records |

The earlier [frozen-input guide](frozen-inputs.md) covers the earlier study's
collections, not all additions above. A public archive containing the complete
current-study handoff is still required for fresh-clone numerical reproduction.
Local file availability is not a public release. Some prepared-input paths are
pinned in `code/clmpt_suite/data/common.py`; preserve their expected layout when
restoring that release rather than changing source hashes to bypass checks.

## Gene-prioritization workflow

1. Use [existing-fold query export](../code/projector/EXISTING_FOLD_EXPORT.md).
   Clinical partitions stay fixed; ontology queries are shared training background.
   Do not use the superseded random ontology split in `export_query_bank.py`.
2. Prepare the seven modality graphs with the [data guide](../code/clmpt_suite/data/README.md).
   Preserve candidate pools, fallback order and the distinction between withheld
   and genuinely absent gene phenotypes.
3. Generate pretraining and query configs from the admitted production protocol.
   The checked-in qualification protocol is not an automatically approved
   production protocol. Config generators hash inputs and executed sources.
4. Run the workers directly or configure a scheduler around the same commands:

```bash
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv-clmpt/bin/python code/clmpt_suite/pretrain/train.py \
  --config PRETRAIN_CONFIG.json --output NEW_PRETRAIN_RUN
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv-clmpt/bin/python code/clmpt_suite/query/code/train.py \
  --config QUERY_CONFIG.json --output NEW_QUERY_RUN
```

The uppercase paths are required external inputs, not included example data.
Use `make_config.py --help` in the corresponding directory to inspect the exact
fields; the [query guide](../code/clmpt_suite/query/README.md) describes conditions.
Exit 75 is a saved pause: rerun the same config and output directory to resume.
A full resume state is different from a model-only inference export.

5. Freeze selection on validation. Keep raw and calibrated selections separate.
   The common recipe is selected by the declared validation leaderboard; never
   choose it using TEST. The main PFS fold/seed design has 19 unique pairs:
   ten folds at seed 0 and ten seeds on fold 0, with the shared pair counted once.
6. Score TEST only with the required release record:

```bash
.venv-clmpt/bin/python code/clmpt_suite/query/code/test_eval.py \
  --config TEST_CONFIG.json --output NEW_TEST_OUTPUT
```

Historical production readouts and the later fixed-TRAIN analysis are distinct.
The raw matrices may be reused, but the calibration population must match the
reported analysis. Do not label evaluation-panel calibration as fixed-TRAIN.

## Patient-specific variant workflow

Use the [patient-query guide](../code/embedpvp_transfer/README.md) and
[baseline/aggregation guide](../code/embedpvp_baselines/README.md). Score columns
can cover the union of genes, but each patient ranks only their own candidate
variants. A maximum over mapped gene scores supplies a variant's phenotype score.

The benchmark has 447 validation and 920 TEST patients. Causal variants absent
from the candidate list (13 validation, 16 TEST) are misses for Hits and reciprocal
rank; mean rank is reported over recoverable cases. Missing gene annotations are
a separate issue. Preserve both known/novel gene strata and the full cohort.

Cache raw scores, fixed-TRAIN moments and CADD components. Select raw versus
calibrated, weighted-CADD weights, and the aggregation rule on validation by
Hits@10, Hits@1, then MRR. Apply the frozen choice unchanged to all TEST strata.
PHIVE and HiPhive native replay also requires the external adapter and resources.

## Verification and limits

The [audit record](repository-audit.md) distinguishes software checks from full
numerical reproduction. CPU tests do not establish CUDA resume parity, complete
artifact availability or agreement of regenerated paper tables. Source-pinned
workers are deliberately retained without deduplicating their implementations.
