# Fixed EmbedPVP phenotype query transfer

The active query implementation is `query/code/train.py`. It reuses the frozen
ComplEx/CLMPT model, full13 sampler, objective, LOO calibration and checkpoint
selector. Clinical evaluation ranks each patient's existing unique variants by
the maximum mapped gene score, with native median-over-variant score fallback
and deterministic average ties.

Validation retains 447 patients. The 434 recoverable cases form the ranking panel;
13 absent targets contribute zero Hits and reciprocal rank to the full panel.
Their ranks are null; mean rank covers recoverable cases only. Both raw and
VAL-LOO heads keep their own step-zero Hits@1/Hits@10 floors and prefer Hits@10, Hits@1, MRR, lower mean rank,
then earliest step. The calibrated head is primary. The historical provenance
of candidate ascertainment remains uncertain; no independence claim is made.

`prepare_patient_validation.py` extracts score-free identities from the existing
validation archives. `stage_patient_query.py` requires the recorded user decision
and preserves the native 1,931 clinical TRAIN positive/negative domain. A 537-gene
validation candidate union supplies score columns and per-gene LOO moments;
each patient competes against their own variants. No global ranking pool is
imposed. The ontology bank reuses 152,332 core + 7,431 additional queries.

Production uses a verified final 1,055,750-update fresh initializer and one seed 0
shared/full13 trajectory: LR 0.0001, temperature 0.1, weight decay 0.0001,
96 ontology + 32 clinical profiles, 128 typed negatives and 20,000 updates, evaluating
at step 0 and every 500 updates. Preserve logs, full-state checkpoints, both
selected model checkpoints and all 41 validation score matrices. No HPO or TEST
selection is performed.

```bash
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python code/embedpvp_transfer/query/code/train.py \
  --config CONFIG.json --output NEW_RUN
```

`query_qualification.py` runs one 200-update uninterrupted trajectory and an
11-update pause followed by exact resume to 200 on the same GPU. It preserves the
step 11 full checkpoint, compares model/optimizer/sampler/RNG, both score views,
patient panels and head selections. Qualification evaluates 0/200 and has no
scientific result or TEST access. Reserve at least 24 GiB.

```bash
python code/embedpvp_transfer/query_qualification.py \
  --worker code/embedpvp_transfer/query/code/train.py \
  --config QUALIFICATION.json --output NEW_QUALIFICATION
```

Fixed-TRAIN reference inference and accepted terminal TEST reporting follow
separate reviewed gates. Save full raw gene scores and 2,450 individual TRAIN
reference scores for later calibration and CADD fusion. CADD and native aggregation replay are documented in
[`../embedpvp_baselines/README.md`](../embedpvp_baselines/README.md).
Earlier global-pool finalization scripts are historical preparation helpers;
they are not used by this patient-variant workflow.

## Dependencies and historical helpers

Use the root `requirements-clmpt.txt` in a separate Python 3.11 environment.
The four official CLMPT reference files must be supplied under `query/references/`
with the hashes expected by the admitted protocol. They are not distributed here.

`clinical_metrics.py` imports `common_evaluate`, installed into the staged worker
by `finalize_query.py`; it is not a standalone command. These global-pool helpers
are retained for provenance and are not the patient-specific production evaluator.
