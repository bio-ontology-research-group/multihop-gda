# Fixed EmbedPVP phenotype query transfer

The active query implementation is `query/code/train.py`. It reuses the frozen
ComplEx/CLMPT model, full13 sampler, objective, LOO calibration and checkpoint
selector. Clinical evaluation ranks each patient's existing unique variants by
the maximum mapped gene score, with native median-over-variant score fallback
and deterministic average ties.

Validation retains447patients. The434recoverable cases form the ranking panel;
13absent targets contribute zero Hits and reciprocal rank to the full panel.
Their ranks are null; mean rank covers recoverable cases only. Both raw and
VAL-LOO heads keep their own step-zero H1/H10floors and prefer H10,H1,MRR,lowerMR,
then earliest step. The calibrated head is primary. The historical provenance
of candidate ascertainment remains uncertain; no independence claim is made.

`prepare_patient_validation.py` extracts score-free identities from the existing
validation archives. `stage_patient_query.py` requires the recorded user decision
and preserves the native1931clinical TRAIN positive/negative domain. A537-gene
validation candidate union supplies score columns and per-gene LOO moments;
each patient competes against their own variants. No global ranking pool is
imposed. The ontology bank reuses152332core+7431additional queries.

Production uses a verified final1055750-update fresh initializer and one seed0
shared/full13 trajectory:LR0.0001,temperature0.1,weight decay0.0001,
96ontology+32clinical profiles,128typed negatives and20000updates, evaluating
at step0 and every500updates. Preserve logs, full-state checkpoints, both
selected model checkpoints and all41validation score matrices. No HPO or TEST
selection is performed.

```bash
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python code/embedpvp_transfer/query/code/train.py \
  --config CONFIG.json --output NEW_RUN
```

`query_qualification.py` runs one200-update uninterrupted trajectory and an
11-update pause followed by exact resume to200on the same GPU. It preserves the
step11full checkpoint, compares model/optimizer/sampler/RNG, both score views,
patient panels and head selections. Qualification evaluates0/200and has no
scientific result or TEST access. Reserve at least24GiB.

```bash
python code/embedpvp_transfer/query_qualification.py \
  --worker code/embedpvp_transfer/query/code/train.py \
  --config QUALIFICATION.json --output NEW_QUALIFICATION
```

Fixed-TRAIN reference inference and accepted terminal TEST reporting follow
separate reviewed gates. Save full raw gene scores and2450individual TRAIN
reference scores for later calibration and CADD fusion. CADD is deferred.
Earlier global-pool finalization scripts are historical preparation helpers;
they are not used by this patient-variant workflow.
