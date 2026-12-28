# CLMPT typed PF pilot: query stage

This package trains and evaluates the CLMPT query model for a fold-0, seed-0 diagnostic on the PF graph.
The diagnostic crosses two graph modes with two clinical readouts. It is an isolated copy of the suite
query engine in `../clmpt_suite/query`. That engine is pinned and is not modified. No result in this
repository has been produced by this package yet, and the package has not been executed or qualified.

## Conditions

| condition | graph mode | encoder | clinical score |
|---|---|---|---|
| `ordinary_shared` | ordinary | `shared` | cosine of the joint profile query with the gene |
| `ordinary_and` | ordinary | `and_product` | mean over phenotype branches of log-sigmoid(branch cosine / 1.0) |
| `typed_shared` | typed | `shared` | as `ordinary_shared`, with typed phenotype anchors |
| `typed_and` | typed | `and_product` | as `ordinary_and`, with typed phenotype anchors |

`ordinary_shared` is the existing production run `main-PF-f0-qs0-full13-shared`. It is reused only if
`make_config.py reuse` passes on its retained files. Otherwise this package runs it.

**Typed anchors.** In typed mode, each clinical profile phenotype p with typed facts (p, r, n) from the
annotation lookup has a contextual anchor. The anchor is token 0 of the existing CLMPT-layer Transformer,
applied to the sequence made of the phenotype embedding followed by one message per fact. Each message is
the official ComplEx `estimate_head_emb(E(n), R(r))` for the forward role r. Sequences are grouped by
exact degree, so attention never sees padding. Phenotypes without annotations keep their embedding
exactly. Anchors are recomputed from the live embeddings at every encode call, so no embedding is cached
across updates. Each anchor stays a constant during the two CLMPT rounds. Ontology query constants and
phenotype IDs are unchanged. No parameter is added. The typed initializer has 664 relation rows: the 624
ordinary rows with their IDs unchanged, plus 20 typed roles and their inverses. `relations.json` holds
this complete map. The loader checks that its IDs are dense over all 664 rows, that each appended role
and its inverse sit at their declared adjacent IDs, and that the bank's four clinical relations resolve to
the same ordinary IDs in it.

**Product AND.** Each phenotype becomes its own two-hop branch with its own disease variable. Training
and inference call the same per-profile scorer, `model.branch_product_scores`. The clinical contrastive
loss divides that score by the frozen temperature 0.1. Ontology rows keep cosine over temperature. The
cosine inside the log-sigmoid is bounded, unlike the ULTRA logits, so the effective curvature and gradient
scale differ from ULTRA. The C/D conditions change the query topology and the readout together, so they
do not isolate the operator. No single pooled vector reproduces the AND score. Each fit archive stores
the full candidate score matrix, the unit branch vectors, the branch counts and the branch phenotype IDs,
so any score can be recomputed. The empty control is a phenotype-free shared-path cosine. It is
descriptive only and never enters selection.

## Setup

You need Python with PyTorch (CUDA) and NumPy. Place the four official CLMPT source files in
`references/` (`official-clmpt.py`, `official-complex.py`, `official-transformer.py`,
`official-training.py`). They are not distributed because the upstream repository has no license. Their
SHA-256 values are pinned in the protocol and in `code/packed_encode.py`. Set
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTHONHASHSEED=0`.

Inputs:
- the fold-0 query bank (`banks/fold0`, COMPLETE SHA-256 `8f34c9d2…`);
- the typed input specification directory, holding `manifest.json`, `annotation-lookup.json` and
  `relations.json`;
- the ordinary PF initializer (SHA-256 `805e4324…`);
- a typed PF ComplEx initializer, pretrained on the ordinary PF graph plus the typed edge delta at the
  frozen pretraining recipe;
- `suite-query-v2.json`, the suite production protocol (SHA-256 `9379ebe9…`).

## Commands

```
cd code
python make_protocol.py --base-protocol suite-query-v2.json --typed-input-dir TYPED_DIR --bank-dir BANK \
    --typed-graph-complete-sha256 H --typed-initializer-sha256 H --output ../protocols/typed-pilot-v1.json
python make_config.py plan --protocol ../protocols/typed-pilot-v1.json --data-dir BANK \
    --ordinary-pretrained ORD.pt --typed-pretrained TYPED.pt \
    --typed-lookup TYPED_DIR/annotation-lookup.json --typed-relations TYPED_DIR/relations.json --output-dir CONFIGS
python make_config.py validate --config CONFIGS/pilot-PF-f0-qs0-full13-typed_and.json --output receipt.json
python make_config.py reuse --protocol ../protocols/typed-pilot-v1.json --config EXISTING/config.json \
    --complete EXISTING/training/COMPLETE.json --output reuse.json
python train.py --config CONFIGS/pilot-PF-f0-qs0-full13-typed_and.json --output RUN_DIR [--allocation-stop-at UNIXTIME]
```

To run the ordinary conditions before the typed initializer exists, write the ordinary-only protocol
instead. It has the same recipe, bank and ordinary initializer. It marks the typed initializer
unavailable and admits only `ordinary_shared` and `ordinary_and`. `make_config.py` and `train.py`
refuse `typed_shared` and `typed_and` under it. Typed runs need the full protocol, which takes both typed
hashes. The two protocols have different hashes, so a run's identity records which protocol admitted it.

```
python make_protocol.py --base-protocol suite-query-v2.json --typed-input-dir TYPED_DIR --bank-dir BANK \
    --ordinary-only --output ../protocols/typed-pilot-v1-ordinary-only.json
python make_config.py plan --protocol ../protocols/typed-pilot-v1-ordinary-only.json --data-dir BANK \
    --ordinary-pretrained ORD.pt --output-dir CONFIGS
```

`make_config.py build --condition C [--purpose qualification --maximum-steps N --evaluation-every-updates K]`
builds a single config. `train.py` returns 0 when the run is complete. It returns 75 when it pauses with a
consistent saved state; rerun the same command to resume. On error it writes `ATTENTION.json`. The output
contract matches the suite engine: `identity.json`, `progress.json`, `updates.jsonl`, `curve.json`,
`selection.json`, `fits/fit-step-*.npz` with metrics JSON, model-only initial, raw-best and
calibrated-best weights, and `COMPLETE.json`. This package adds `typed-inputs.json`, which records the
lookup verification receipt.

The frozen recipe is AdamW with learning rate 1e-4 and weight decay 1e-4, temperature 0.1, and the full13
`F13_sqrt` mixture: 96 ontology rows, 32 clinical rows and 128 negatives per update. Runs take 20,000
updates with VALIDATION every 500. Raw and calibrated checkpoints are selected separately, each against
its own step-0 floor. TEST is never scored.
