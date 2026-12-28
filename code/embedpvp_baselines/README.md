# Patient-specific baselines and aggregation

These scripts prepare retained gene-score matrices and evaluate variant ranking
on the frozen clinical benchmark. They are separate from the earlier global
gene-pool diagnostics. Start with the root [reproduction guide](../../docs/multihop-reproduction.md).

## Dependencies

- Numerical score replay: NumPy and Python. Use the runtime recorded in the replay
  configuration; the CLMPT environment is defined in `requirements-clmpt.txt`.
- INDIGENA training/inference: PyTorch, PyKEEN and pandas, with this repository's
  `code/link_gda` modules. The earlier baseline stack is pinned in `requirements.txt`.
- Semantic scoring: the existing Groovy drivers under `code/baselines`, JDK and
  SML 0.9.1. `semantic_dependency_probe.groovy` checks dependency resolution only.
- Native PHIVE/HiPhive: `native_source_directory` in the config must contain the
  retained EmbedPVP2 `run_native_score_tables.py` adapter and its dependencies,
  plus the exact Exomiser resources and Java runtime used by that campaign.
  This adapter is outside this repository. Its config-bound source hashes are
  required; a generic Exomiser installation alone is insufficient.

No new provider download is equivalent to the frozen annotation snapshot. The
current public artifact handoff is incomplete; see the reproduction guide.

## Entry points

| Task | Script |
|---|---|
| Audit patient candidate identities | `audit_patient_candidates.py` |
| Train and infer matched INDIGENA | `indigena_matched.py`, `indigena_matched_inference.py` |
| Stage and collect semantic scores | `prepare_semantic.py`, `collect_semantic.py` |
| Construct fixed-TRAIN score readout | `assemble_fixed_train.py` |
| Cache pathogenicity components | `cache_cadd_components.py` |
| Freeze weighted-CADD choice on validation | `select_cadd_weight_refined68.py` |
| Replay frozen cached scores | `replay_cached_cadd.py`, `evaluate_frozen_variant_cache.py` |
| Native aggregation replay | `native_validation_replay.py`, `native_combination_replay.py` |
| Select raw/calibrated mode on validation | `select_cached_validation_mode.py`, `select_native_validation_mode.py` |
| Select aggregation on validation | `select_validation_aggregation.py` |

All commands run from the repository root. For the accepted config schema and
required paths, inspect `--help` and the script's config checks. For example:

```bash
python code/embedpvp_baselines/select_validation_aggregation.py \
  --config VALIDATION_SELECTION_CONFIG.json --out NEW_SELECTION.json
python code/embedpvp_baselines/native_validation_replay.py --config NATIVE_VAL_CONFIG.json
```

Configs and approval records bind specific source and input hashes. Do not invent
an approval record or remove an assertion to make a different dataset pass.
Most scripts are frozen benchmark replay programs, not general-purpose APIs.
`evaluate.py` is an earlier gene-pool evaluator; it is not the final patient-variant
ranking workflow. `select_cadd_weight.py` retains the earlier coarse search;
`select_cadd_weight_refined68.py` implements the subsequently approved weight grid.

The final comparison uses validation-selected scoring mode and aggregation, fixed
for TEST and every stratum. Retain native logs and cached ranks as well as summary
metrics. Do not choose an aggregation by its TEST performance.
