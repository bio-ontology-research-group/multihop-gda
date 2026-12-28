# Repository audit: 28 December 2026

## Merge and scope

`study/compositional-gda-1p` at `9071e66` contains `main` at `f95e901`.
The integration is a fast-forward: no upstream changes were dropped or conflicts
resolved by replacing files. The cleanup does not change trained model equations,
losses, sampling, checkpoint selection, candidate pools or reported numerical results.

An independent read-only review checked the public workflow and source layout.
Findings were checked against the files before edits; the final review found no
blocking corrections.

## Cleanup

- Made Multihop-GDA the root entry point and archived the earlier PhenoQuery README
  with its relative links updated.
- Added a current reproduction guide, separate CLMPT dependency pins, and a guide
  to patient-specific baselines and score aggregation.
- Corrected stale launch-status claims and ambiguous query-worker command paths.
- Added an explicit-dependency QueryProjector compiler with a source/jar/dependency
  receipt; the existing legacy graph-projector compiler is unchanged.
- Replaced personal deployment addresses in generated instructions with placeholders.
- Removed two personal session-notification scripts and four upstream reference
  copies from current Git tracking. Their local files are preserved. Reference
  source hashes remain in protocols; matching upstream sources must be supplied
  separately. No Git history was rewritten.
- Ignored local agent files, dated run directories, environment directories and
  new private notes. Existing tracked provenance records remain available.
- Fixed two Python escape warnings without changing emitted LaTeX strings.

## Checks performed

| Check | Outcome and limit |
|---|---|
| Python source compilation before cleanup | 490 tracked Python files compiled; two escape warnings corrected |
| Focused compositional CPU regression | 162 passed; covers models, preparation, history, launch and pause/resume helpers |
| Local documentation links and formatting | New guide links resolve; both escape fixes preserve formatter output exactly |
| Fresh staged-tree regression | 161 passed, 1 skipped because local deployment notes are absent; same focused test set |
| Key CLI help | 10 entry points passed both locally and from an export of the staged Git tree without local data/reference files, including query/pretraining workers, native replay and aggregation selection |
| QueryProjector compiler | Compiled the Scala source with the existing compatible dependency jars; emitted a hash receipt; all 49 class files match the retained build byte-for-byte |
| Legacy layout/resource checks in the lightweight environment | 5 passed, 2 failed because `click` is absent; not a successful complete legacy run |
| Calibration/candidate test collection in that environment | Blocked by missing `click` and `pandas`; these require the separate baseline environment |

The focused tests used Python 3.12, PyTorch 2.6.0+cpu and NumPy 2.2.6 in the
existing diagnostic environment. CLI checks used that environment too. They do
not validate the documented Python 3.11/NumPy 1.26.4 GPU training environment.
No full-data retraining, numerical table regeneration, CUDA equivalence test or
fresh dependency installation was performed during this cleanup.

## Remaining reproducibility work

1. Publish the complete current-study artifact handoff: prepared banks and graphs,
   admitted production protocols, selected checkpoints, calibration references,
   raw score matrices, variant components and selection records.
2. Establish redistribution terms and a versioned acquisition procedure for the
   exact upstream CLMPT references. Excluding them from the current tree does not
   remove copies from earlier Git history.
3. Release or document access to the native EmbedPVP2 aggregation adapter and exact
   Exomiser/JVM resources. Current native replay imports that external adapter.
4. Validate a clean environment against the full relevant baseline and query tests,
   then replay the published tables from the released artifacts.
5. Keep frozen source revisions for old runs. The preparation and deployment
   controllers retain historical layouts and source checks; they are not generic
   plug-and-play data pipelines. Their scientific workers must not be silently
   deduplicated or substituted when resuming retained jobs.

This audit improves code organization and documents the reproduction boundary;
it does not certify that an external user can yet reproduce every paper result
from a fresh clone.
