# Resumable Bach → three-composer workflow

`scripts/run_bach_workflow.py` prepares Bach XML passages, extracts their features,
reuses compatible vectors, generates missing embeddings and joins them with the
existing clean Chopin/Mozart analysis. It does not use the nine unresolved legacy
Chopin MIDI/XML correspondences.

The default inputs are the committed Bach manifest (XML rows only), the clean
Chopin/Mozart passage/feature paths recorded in the XML expansion analysis summary,
the existing text bundle and the committed HPC inventory. No new data download or
prompt embedding run is needed. Paths can be overridden explicitly.

## Run it one phase at a time

Run from the repository root in the project's HPC environment. Keep substantial
work off the management/login node. Use an allocated CPU session for preparation
and analysis, and an allocated GPU session for embedding. The script submits no
Slurm jobs and reserves no resources itself.

Choose one new run directory and keep using it:

```bash
export BACH_RUN_ROOT=/share/users/student/w/wshelor/piano-clamp-runs/bach_xml_v1
```

**1. CPU preparation and reuse check**

```bash
python scripts/run_bach_workflow.py --output-root "$BACH_RUN_ROOT" --phase prepare
```

This validates the selected Bach XML scores, excludes MIDI inputs and invalid
scores, deduplicates identical source files, prepares 4/8/16-bar windows with 50%
overlap, and extracts features from the exact saved XML bytes. It then checks the
inventory for compatible passage embeddings. Reuse requires matching model space,
checkpoint, CLaMP vendor revision, normalization and passage content hash.

Read `embedding_plan.json` before allocating a GPU. It reports the actual unique
pending contents after reuse. Start with a small representative pilot if runtime
and memory measurements are unavailable. `--limit-works 1` creates a small selection;
use a separate pilot output root, keeping the pilot outputs for later reuse. The
workflow refreshes the inventory to include its published pilot bundle.

The implementation is sequential and does not benefit from multiple GPUs.
Size CPU/RAM/walltime requests from the pilot or a comparable completed run, with
headroom for model startup and the longest selected passage. No unmeasured memory
or walltime value is a requirement. Follow `docs/hpc_resource_requests.md`.

**2. Missing embeddings, using one GPU**

```bash
python scripts/run_bach_workflow.py --output-root "$BACH_RUN_ROOT" --phase embed
```

Completed CPU items are verified and reused. New vectors are written atomically,
one at a time, after each inference chunk (default 25 unique contents). Duplicate
passages share one vector. A failed inference process stops further chunks,
preserves completed vectors and publishes a partial bundle when possible. It
does not launch the combined analysis until embedding coverage is complete.

After correcting the problem, rerun the **same command**. It retries missing or
failed work; it does not need `--resume` or `--force`. `--chunk-size` can be changed
without discarding completed vectors. Smaller chunks reduce the work that might
need repeating if the backend process is killed before returning a chunk.

If the inventory already contains every required vector, this phase needs no
model inference. `--device cpu` is available explicitly; CUDA is the default to
avoid accidentally starting a large CPU inference run.

**3. CPU combined analysis**

```bash
python scripts/run_bach_workflow.py --output-root "$BACH_RUN_ROOT" --phase analyze
```

This checks the Bach bundle, joins reference passage features to the clean
Chopin/Mozart vectors, checks available provenance fields, and writes a combined
bundle containing only passages with features. All three composers must have
4/8/16-bar coverage. Conflicting provenance, duplicate IDs and incompatible
models stop this stage rather than producing a misleading comparison.

The existing feature/embedding analysis then runs at work level, with the existing
prompt embeddings and 10 principal components. Its tables include PCA, feature
correlations, prompt similarities and matched prompt axes. The old two-composer
centroid-axis calculation is intentionally absent with three composers; this is
not a trained classifier or an independent validation benchmark.

`--phase all` runs these phases in order within one existing allocation. Splitting
them keeps CPU work out of GPU allocations. A later phase always checks its
prerequisites and reuses valid per-item checkpoints automatically.

## Progress and recovery

```bash
python scripts/run_bach_workflow.py --output-root "$BACH_RUN_ROOT" --phase status
```

Important files under the run directory:

| File/directory | Purpose |
|---|---|
| `progress.json` | Current phase, stage results, errors and inventory refresh status |
| `failures.csv` | Failures/exclusions from the latest invocation |
| `checkpoints/` | Atomic successful score, passage, feature and analysis checkpoints |
| `validated_scores.csv`, `score_aliases.csv` | Accepted XML sources and exact-source deduplication |
| `prepared/`, `prepared_passages.csv` | Permanent, content-hashed XML inputs and their provenance |
| `bach_features.csv` | Features extracted from those exact saved passages |
| `embedding_plan.json` | Counts of reusable and still-pending embeddings |
| `embeddings/passages/` | Bach bundle and checked per-content vector cache |
| `combined/` | Compatible three-composer vectors and corresponding features |
| `analysis/` | Final analysis tables and report |
| `logs/` | Model/analysis output and workflow error traceback |

A bad individual score or feature extraction is recorded and excluded while other
items continue. Failed items are retried automatically next time. A failed stage
blocks its dependent stages; completed independent items remain saved. Exclusions
are reported, so successful execution does not imply every selected score passed.

Changed source bytes invalidate the affected preparation/features. Missing or
damaged output files are rebuilt. Cached vectors require a valid shape, finite
normalized values, matching model provenance and a stored vector checksum.
Changing the model, input directory paths or pilot selection requires a new run
directory. One workflow process at a time may write a given run directory.

Ctrl-C and SIGTERM preserve completed checkpoints and attempt the final inventory
refresh. A hard kill, node loss or filesystem failure can prevent cleanup; rerun
the same phase when the allocation/filesystem is available again. Progress inside
the current backend chunk is only available after that chunk returns.

## Inventory and resource accounting

Every phase that can write artifacts refreshes the inventory as its final external
operation, including after failures. It preserves the inventory's existing root
list and adds the new Bach and combined output roots. A failed refresh is visible
in `progress.json` and returns a nonzero exit status without discarding progress.

After the run, inspect and commit the lightweight inventory changes:

```bash
git diff -- reports/hpc/artifact_inventory
git add reports/hpc/artifact_inventory
git commit -m "Refresh HPC embedding inventory after Bach workflow"
```

Keep the raw matrices, prepared scores and run directory on the HPC. Use completed
job accounting to refine the next allocation; do not cancel a suitable queued job
solely to try a smaller request.

## Overrides

Useful options are `--config`, `--manifest`, `--corpus-root`, `--reference-bundle`,
`--reference-features`, `--prompt-bundle`, repeated `--reuse-bundle`, `--inventory`,
and `--inventory-output`. Reference features must be per-passage rows, not the
work-level `aligned_feature_embedding_units.csv` summary.

The configured corpus root is respected. `PIANO_CLAMP_CORPUS_ROOT` is only needed
when a chosen path/config references it. For that case on the HPC:

```bash
export PIANO_CLAMP_CORPUS_ROOT=/home/student/w/wshelor/share/datasets/classical-performance-corpus
```

Global input preflight runs before output creation or model loading. The CPU phases
use no CLaMP runtime; actual inference additionally verifies the installed vendor
revision and checkpoint bytes against the existing reference bundle.
