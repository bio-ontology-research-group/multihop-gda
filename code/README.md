# Code

Start with the [current reproduction guide](../docs/multihop-reproduction.md).
This directory contains both current workers and frozen historical diagnostics.

Active tools live under `code/`. [Code layout](../docs/code_layout.md) maps the
existing packages and their former locations.

## Frozen clinical baseline preparation (`embedpvp_baselines/`)

These tools qualify and stage the frozen clinical TRAIN2450/VAL447/TEST920
baseline suite without HPO. `qualify.py --out NEW_INVENTORY.json` records source
and artifact hashes and array identities without inference or metrics.
`prepare_semantic.py` stages case profiles for the existing SML Resnik-BMA,
Lin-BMA and SimGIC exporters; `prepare_indigena.py` packages an existing complete
INDIGENA score matrix. Both require explicit input paths and fresh destinations.

`evaluate.py` accepts an NPZ containing `raw`, `cases`, `genes`, `reference`,
`reference_cases` and optional boolean `valid_profiles`, a targets TSV with
`case_id,target_gene`, and ordered pool/TRAIN text files. It reports raw and
fixed-TRAIN results with average ties and expected rank for absent targets or
profiles. Complete pool score coverage is required. Evaluation and the
`infer_full_domain.py` upstream inference adapter require a hash-bound protocol
acceptance/GO JSON receipt. Their `--help` documents the required paths.
The latter changes upstream candidate discovery to an explicit complete gene
domain and preserves upstream graph, checkpoint and readout procedures.
For the patient-specific variant workflow and aggregation entry points, see
[the baseline guide](embedpvp_baselines/README.md). This generic gene-pool evaluator
is not the final patient-variant evaluator.

## Compositional gene–disease association (`compositional_gda/`)

Path query-embedding models (GQE/TransE path, Query2Box, BetaE, GeometrE)
trained on one-hop facts and validated on composed two-hop phenotype queries.
See [the workflow](../docs/compositional-gda.md) for the input format,
configuration keys, outputs and the pause/resume protocol.

| module | role |
|---|---|
| `prepare.py` | builds a prepared fold from the frozen benchmark inputs |
| `models.py` | the four method families and the shared loss |
| `data.py` | prepared-fold verification, one-hop and two-hop query indices, checkpointable single and mixed samplers |
| `evaluate.py` | forward and inverse two-hop scoring, aggregation, calibration, ranks, selection |
| `train.py` | training (one-hop, or the two-hop diagnostic and its one-hop control), validation, selection publication, pause and resume |
| `recompute.py` | recomputes metrics and selections from saved validation arrays |
| `fit_diagnostics.py` | read-only training-fit ranks of a completed run's checkpoint on sampled training-graph queries |
| `debug_train.py` | bounded training-only fixed or resampled positive 1p/2p memorization with paired all-entity or candidate-gene negatives |

Run the separate training-only memorization diagnostic with a JSON object containing
`model` (the ordinary training configuration) and `debug` keys
`negative_pool` (`all_entities` or `candidate_genes`), `queries_per_structure`,
`sample_seed`, `expect_sample_sha256`, and `fit_every`. Optional
`positive_sampling` accepts `fixed` (default) or `full_answers`:

```bash
python code/compositional_gda/debug_train.py --config DEBUG_CONFIG.json --run-dir NEW_DEBUG_RUN_DIR --device cuda --deadline-seconds 10200
```

It trains an equal mixture of inverse association 1p and inverse 2p queries
from the training graph. `full_answers` draws one target uniformly from the
query's complete known training answers on each occurrence. Its independent
seeded target generator leaves query positions and negative draws unchanged
relative to the fixed target arm. `training.jsonl` records separate hashes for
positions, negatives, actual positives and the original fixed positives.
`exposure-counts.npz` records target occurrence counts aligned with the sampled
answer columns; counts and the target generator state persist in `resume.pt`.
The resampled diagnostic compares both arms from retained full score matrices:
each answer receives a filtered average-tie rank after removing other known
answers. Query macro Hits@10/MRR average within each query before averaging
queries; answer micro metrics weight every answer equally. Original fixed
target metrics are reported alongside them. This remains a training fit check. Both negative pools filter complete known
answer sets; typed negatives draw from the full frozen candidate-gene pool.
Architectures, query loss and membership loss use the existing source. Every
scheduled fit saves complete candidate-gene score matrices, ranks and a
checkpoint; `training.jsonl` records loss, gradient and sampled-negative
composition/margin diagnostics. No held-out profile is scored or checkpoint
selected. Repeat the identical command to resume from `resume.pt`; exit 75
means paused and changed source/data/configuration/device identities refuse
continuation. `COMPLETE.json` records output digests. Static review passed. The first paired BetaE debug runs have completed initial
full-pool fits and hundreds of finite updates with matching positive-stream
hashes. Full campaign completion and interruption/resume execution remain pending.

A completed diagnostic can continue to a larger fixed budget in a fresh directory:

```bash
python code/compositional_gda/extend_debug.py --config EXTENDED_CONFIG.json --run-dir NEW_EXTENDED_RUN_DIR --extend-from COMPLETED_PARENT_RUN --device cuda
```

Only `model.steps` and `model.name` may change. The extension checks all parent
artifact digests and original source/data/device identities, then requires exact
replay of the parent final score matrices. It inherits optimizer, every RNG,
target exposure counts and complete history. Parent fit archives and checkpoints
are copied unchanged; inherited checkpoints retain their original identity.
New identity/provenance records the parent identity, completion and resume hashes
and the extension module hash. Subsequent checkpoints use the new identity.
The parent remains immutable; the larger final budget supplies the stopping rule.
This extends the training memorization diagnostic and does not evaluate held-out data.

Set up an environment and run the tests:

```bash
python -m venv .venv-compositional
.venv-compositional/bin/pip install -r requirements-compositional.txt
.venv-compositional/bin/python -m pytest tests/test_compositional_models.py tests/test_compositional_resume.py
```

For an explicit auxiliary mixture, optional
`negative_sampling: "candidate_gene_answers"` draws negatives from the frozen
candidate genes when the query ends with `inverse:associated_with` (including
inverse two-hop queries). Every other final relation retains the original
uniform all-entity negatives. Both paths reject complete known answer sets.
The candidate pool digest and semantic relation enter the identity; group logs
retain total negatives, gene negatives, and candidate-pool draws. The default
is `all_entities`. Positive targets already resample uniformly from complete
known answers in both modes. Auxiliary quotas match total query slots and the
base stream; the four-relation one-hop control has a different distribution
of terminal entity types from the two-path mixture.

Train one run, then check its selection from the saved arrays:

```bash
python code/compositional_gda/train.py --config CONFIG.json --run-dir RUN_DIR --device cuda --deadline-seconds 11400
python code/compositional_gda/recompute.py --run-dir RUN_DIR --data-dir PREPARED_FOLD
```

Setting `auxiliary` to `two_hop` or `one_hop_readout` with `auxiliary_slots`
runs the two-hop training diagnostic or its matched one-hop control; see
[the workflow](../docs/compositional-gda.md#two-hop-training-diagnostic).

Score how well a completed run fits its training graph:

```bash
python code/compositional_gda/fit_diagnostics.py --run-dir RUN_DIR --data-dir PREPARED_FOLD --output NEW_DIR \
    --device cuda --queries-per-relation 256 --seed 0 --expect-sample-sha256 SAMPLE_SHA256
```

The output directory must not exist. `--sample-only` builds and saves only the
query sample, on CPU, which gives the value for `--expect-sample-sha256`.

Exit code 0 means complete, 75 means paused and resumable with the same
command, and 3 means another process holds the run directory.

The optional `scripts/compositional/launch_checked.py` launcher checks two GPU
resume-test reports and the prepared data hashes before starting a pilot campaign.
See the [compositional study guide](../docs/compositional-gda.md) for the GPU check.

Inspect completed fixed-target GeometrE checkpoints without training:

```bash
python code/compositional_gda/geometre_probe.py --campaign COMPLETED_DEBUG_RUNS --output NEW_PROBE_DIR --device cuda:0
```

The probe recomputes full candidate scores and average filtered ranks at
updates 0, 250, 1000 and 2000 for both membership signs. It retains competitor
margins, box geometry and gradients of the mixed query objective and membership
term. Input completion digests and the model source must match. Raw gradient
norms describe the diagnostic batch; they are not Adam update sizes.

Run the matched uniform versus hard-negative training diagnostic:

```bash
python code/compositional_gda/geometre_hardneg.py --config MINING_CONFIG.json --run-dir NEW_RUN_DIR --device cuda:0 --deadline-seconds 10200
```

The configuration has the existing debug `model` and `debug` objects plus
`negative_selection: {"mode": "uniform", "proposals": 256, "selected": 32,
"tie_break": "stable proposal position", "replacement": true}`. Change mode
to `hard` for the paired arm. Both arms score 256 filtered gene proposals
without gradients. Uniform selects the first 32 proposal positions; hard
selects the highest 32 scores with stable ties. Duplicate proposal IDs remain
possible because draws use replacement. Selected scores are recomputed with
gradients under the unchanged objective. Use paired fresh runs with equal
initialization, fixed targets, query and proposal streams and optimizer budgets;
proposal scoring adds work to both arms. The finite diagnostic retains training
logs, score matrices, checkpoints and proposal selection audits at update 1 and
every fit interval. Its metrics describe training fit, not held-out performance.

Continue a completed GeometrE mining diagnostic without changing its parents:

```bash
python code/compositional_gda/extend_geometre.py --config EXTENDED_CONFIG.json --extend-from PARENT_RUN_DIR --run-dir NEW_RUN_DIR --device cuda:0
```

Only the configured name and final step budget may differ. The continuation
checks every parent artifact, reproduces its boundary scores, and restores
optimizer state, all random generators and exposure counts in a new output
folder. Historical checkpoints retain their original parent identity.

For the sequential membership and answer geometry diagnostics:

```bash
python code/compositional_gda/geometre_mechanisms.py --config MECHANISM_CONFIG.json --run-dir NEW_RUN_DIR --device cuda:0
```

The mining configuration additionally supplies
`mechanism: {"membership": "disabled", "answer_geometry": "point"}`.
The paired `box` answer geometry uses the same entity parameter tables and
changes the outside distance to the sum of positive coordinatewise
`absolute center difference + absolute answer offset - query offset`.
The original alpha-weighted center-inside term remains. The outside term is
zero exactly when the answer box is contained in the query box; the total
distance can still be positive. This is an experimental containment variant,
whereas the released method scores answer centers as points. The offset table is shared, but the retained inverse-only diagnostic has
disjoint anchor and gene-answer IDs. Gene offsets are inactive in the point
arm without membership and become active in the box arm, so active capacity
differs despite equal parameter counts.
Keep the membership ablation and answer geometry comparison in separate fresh
runs. Geometry archives retain widths, near-zero fractions, containment and
per-query competitors alongside the ordinary score and checkpoint artifacts.

The standard GeometrE trainer also accepts `membership_mode: "disabled"` as an
explicit loss ablation. This returns no membership auxiliary while retaining
point-answer scoring, the shared entity center table, the source alpha term,
and all query transforms. The original constructor default and original/corrected
modes keep their prior behavior. Configuration, checkpoint reload and run identity
retain the disabled mode; include it in result identifiers. This mode supports
the full mixed-query trainer with positive resampling and `candidate_gene_answers`
negative sampling. A cross-model comparison with BetaE retains distinct family
architectures and gamma settings, even when graph, groups and selection match.

### Isolated phenotype-conjunction diagnostic

`intersection_queries.py` constructs complete training-only answers for two
separate expressions: intersection of phenotype-to-gene path answers, and
projection of a common disease-witness intersection to genes. The latter is a
subset of the former. BMA remains half-max plus half-mean pooling of individual
path scores; it is not assigned a fabricated logical answer set.

The reviewed first bank uses 128 unique phenotype pairs, balanced between equal
and strictly different answer sets, with additional shared-answer-empty contrasts
reserved for evaluation. `intersection_train.py` trains fresh path, gene, or
shared-disease arms with 96 common one-hop and 32 dedicated slots for 10,000
updates. All arms use point answers and disabled membership. Auxiliary negatives
mix 16 uniform typed and 16 context-hard nonanswers, with replacement and rejection
of every complete known answer. Context-hard labels mean observed-graph
nonanswers. Base disease-answer slots use typed training diseases. This is a new
matched comparison between three arms, not a continuation of an earlier trainer.

`intersection_model.py` keeps exact corner intersections and an explicit empty
flag that persists through projection. A midpoint/clamped-radius carrier and a
direct gap penalty provide gradients during training. This carrier is a relaxed
optimization surrogate whenever the logical intersection is empty. Strict
inference abstains; empty rows remain tied after calibration and receive zero
retrieval credit, reported separately from conventional tied ranks. The finite
carrier rankings are a separately labelled diagnostic. Full source, bank and
configuration hashes, all-update sampling audits, score matrices and checkpoints
are preserved. Fixed final 10,000 comparisons use no checkpoint selection.

The bounded protocol, operator review and launcher are under
`notes/compositional-geometre-intersection-20261105/`. This setup does not authorize
an additional full IBEX campaign.

`modelhard_train.py` reuses that shared-conjunction objective for a fresh matched
context versus model-hard comparison. Both arms score and stably sort 512 filtered
full-gene proposals without gradients, retain duplicate proposal positions, then
rescore the actual 32 negatives with gradients. The selection configuration
chooses 16 context negatives or 16 model-selected negatives alongside the same
16 uniform negatives. Queries, positives, common-base negatives, uniform IDs,
proposal IDs and complete-answer weights use separate paired streams. All
proposal IDs/scores and selected positions are saved for every update. Run identity
and checkpoint identity hashes bind the selection configuration. Fixed seed 119
single-phenotype path diagnostics are saved at initialization and final alongside
the inherited full-profile readouts. The reviewed configurations and durable
launcher are under `notes/compositional-geometre-modelhard-20261105/`.

`modelhard_full_train.py` scales the matched shared-query comparison to the
15,682 unique TRAIN pairs from the frozen sampled inventory (not exhaustive pair
enumeration), with 50,000 updates and resampled complete-answer positives. The
128-pair bank remains a fixed training-fit diagnostic. It saves all three
readouts every 1,000 updates and reports fixed-final results as primary;
32-disease validation-selected checkpoints are secondary. Full-state committed
checkpoints bind the optimizer, all sampling and framework RNG states, sources,
inputs, score archives and log prefixes. Restarting the same command resumes
verified progress and preserves uncommitted tails; completed roots are verified
without mutation. A pre-first-commit interruption requires explicit recovery.

```bash
python code/compositional_gda/modelhard_full_train.py \
  --config full-study-config.json --run-dir results/shared-context \
  --device cuda:0 --deadline-seconds 12600
```

The configuration supplies prepared data, the full training bank, the separate
128-pair diagnostic bank, the reviewed pilot parameter file and negative-selection
file with their hashes. `full_validation.py` records strict and relaxed panel
metrics without perturbing training streams. Study setup and independent analysis
are under `notes/compositional-geometre-modelhard-full-20261105/`. Setup source,
import and artifact checks are recorded; resumed optimizer trajectories have not
been runtime validated.

## ComplEx boundary search

The [boundary-search guide](clmpt_boundary/README.md) describes original-taxonomy
pretraining at extended learning rates and epoch budgets, with exact full-state
continuation, saved milestones and utilization-aware allocation handling.

## CLMPT query boundary search

The [query-stage guide](clmpt_boundary_queries/README.md) describes screening the
new ComplEx initializers, independent raw and calibrated checkpoint selection,
shortlisted full-state continuations and the checkpoint transfer workflow.

## CLMPT experiment suite

The [suite orchestration guide](clmpt_suite/README.md) describes staging a campaign,
the qualification of exact pause and resume, the 18-screen query hyperparameter
search with separately selected raw and calibrated checkpoints, the recorded
common-recipe decision and the production plan. The implemented production
execution and inference path is documented in
[production operations](clmpt_suite/production_ops/README.md).

The runtime qualification also requires safe deadlines in every allocation. The
in-job read of the scheduler's overtime grace is retried a bounded number of times,
and every attempt is recorded. Only a recorded, validated grace lets an allocation
run past its requested time. Otherwise it saves and exits inside the requested
time. An allocation that ends after its recorded exit deadline fails qualification.

## Typed PF diagnostic

The isolated [typed PF package](clmpt_typed_pilot/README.md) crosses ordinary and
typed PF graphs with a shared joint-query cosine readout and a separate-branch AND
readout. It uses fold 0 and seed 0 without hyperparameter search. The typed graph
preserves ordinary entity/relation IDs and adds 20 typed phenotype roles and their
inverses, giving 664 relation rows.

The two stages are ComplEx pretraining (rank 400, batch 1,000, Adagrad learning rate
0.2, N3 weight 0.05, 1,055,750 updates) and query training (AdamW learning rate
0.0001, weight decay 0.0001, temperature 0.1, 20,000 updates). Query training keeps
the full13 mixture of 96 ontology rows, 32 clinical profiles and 128 negatives.
Typed profiles use contextual phenotype anchors from the existing Transformer;
AND scores average log-sigmoid of branch cosine with inner temperature 1.0.
The conditions are `ordinary_shared`, `ordinary_and`, `typed_shared` and
`typed_and`. Typed conditions share one newly pretrained initializer.

From the repository root, generate the protocol and configs using verified input
paths and artifact hashes:

```bash
python code/clmpt_typed_pilot/code/make_protocol.py \
  --base-protocol SUITE_PROTOCOL.json --typed-input-dir TYPED_INPUTS \
  --bank-dir BANK --typed-graph-complete-sha256 GRAPH_SHA256 \
  --typed-initializer-sha256 INITIALIZER_SHA256 --output pilot-protocol.json
python code/clmpt_typed_pilot/code/make_config.py plan \
  --protocol pilot-protocol.json --data-dir BANK \
  --ordinary-pretrained ORDINARY.pt --typed-pretrained TYPED.pt \
  --typed-lookup TYPED_INPUTS/annotation-lookup.json \
  --typed-relations TYPED_INPUTS/relations.json --output-dir pilot-configs
python code/clmpt_typed_pilot/code/make_config.py validate \
  --config pilot-configs/pilot-PF-f0-qs0-full13-typed_and.json \
  --output typed-and-admission.json
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
  python code/clmpt_typed_pilot/code/train.py \
  --config pilot-configs/pilot-PF-f0-qs0-full13-typed_and.json \
  --output pilot-runs/typed-and
```

`make_protocol.py --ordinary-only` admits the ordinary conditions before the
typed initializer is available; omit both typed hash arguments in that scope.
`plan` then needs only the ordinary initializer. Reuse of the existing
`ordinary_shared` run requires its identity check; `plan --include-ordinary-shared`
creates a config to run it with this package.

Current scope is VALIDATION only, every 500 updates, with separate raw and
calibrated checkpoint selection against each trajectory's step-0 floors. Outputs
include full candidate score matrices, training logs, full resume state and
initial/raw-best/calibrated-best model states. Exit code 75 records a safe pause;
rerun the same config/output to resume. This diagnostic bundles branch topology
with readout, and typed pretraining with contextual anchors; it does not establish
separate effects of those components.

### Alternative KG backbones (qualification only)

The isolated [KG backbone pilot](kg_backbone_pilot/README.md) implements ComplEx,
RESCAL, TransE, DistMult, ConvE and RotatE adapters for the shared/full13 CLMPT
query stage. Its synthetic mathematical checks, frozen-input config preparation,
reviewed recipe requirement, validation-only commands, saved scores and full-state
continuation contract are documented there. These qualifications have no reported
benchmark results and do not change the production pipeline.

## Fixed EmbedPVP recipe transfer

[`embedpvp_transfer/README.md`](embedpvp_transfer/README.md) documents isolated
PFS graph/bank reuse, the fixed fresh ComplEx recipe and explicit clinical query
admission. Preparation generates hash-bound configs and preserves all clinical
validation cases; it does not run HPO or score TEST.
