# Corpus coverage and MIDI/XML correspondence

## Current deliverables

`reports/research/corpus_coverage/` contains the conservative work coverage table,
source-work aliases, a separate bundle inventory, an alignment-gap queue and input
checksums. Its scope is the selected main/Bach/expansion manifests and the audited
XML candidates, not every composition mentioned in the external corpus registry.

Deduplication uses composer, catalogue and movement. Missing movement evidence,
title/path conflicts and quarantined XML hashes prevent merging. Editions and
checksums remain separate inside a musical-work entry. Unresolved entries are
retained, so the table's row count is **not** a definitive unique-composition count.
It does not rewrite canonical corpus IDs or choose a new representative edition.

Asset availability is `not_checked` unless `--corpus-root` is supplied. Feature
and embedding evidence is joined by original work ID through the alias table.
Missing evidence means **unknown**, not missing on disk. Work-level feature
aggregates and derived PCA projections do not establish complete passage coverage.
Bundle inventory totals are never assigned to individual works.

Regenerate the committed metadata-only report from the repository root:

```bash
python scripts/build_corpus_coverage.py \
  --feature-table reports/hpc/xml_expansion_analysis/tables/aligned_feature_embedding_units.csv \
  --embedding-projection-table reports/hpc/xml_expansion_analysis/tables/embedding_pc_scores.csv \
  --alignment-pilot reports/research/asap_musicxml_audit/correspondence_pilot.json
```

For live coverage, add an explicit `--corpus-root` and repeat `--embedding-table`
with the desired bundle CSVs and `--feature-table` with actual passage-feature CSVs.
Use a separate output directory for live results. The CSV inputs must have
`work_id`; embedding tables must also have `embedding_row`. Additional selected
manifests can be supplied with repeated `--manifest` arguments. All requested
inputs are checked before report files are created. Environment references in
path arguments must be set and nonempty.

## Nine Chopin alignment gaps

The original audit established that upstream XML siblings exist, but not that
their measure numbers or notes match existing MIDI-derived passages. The new
`correspondence_pilot.json` repeats 81 samples with supported music21 9.9.2,
consolidated ties and a search that allows different XML bar grids. It finds:

- 78 samples without an exact XML window;
- 3 Barcarolle samples that fail validation/export;
- 0 approved substitutions.

These are upstream-only simulated passages, **not** verified HPC cache entries.
HPC authentication was unavailable during implementation. The nine gaps remain
open; no existing feature rows or embeddings were backfilled.

The verification tool requires this chain for each successful MIDI-source row:

1. The source MIDI and original XML match the pinned upstream checksums.
2. The prepared passage bytes match both the embedding table's `content_hash`
   and the successful `.resume/state.json` record.
3. Reproducing the original label-based MIDI crop yields the same sounding-note
   signature as that prepared passage.
4. Exactly one positional XML window has the same note pitches, multiplicities,
   onsets, durations, grace events and total duration at 1/960 quarter-note
   resolution. Leading/trailing silence is retained; tie chains are consolidated.
5. Re-parsing the exact XML crop used for features confirms the match again.

No title-only, nearest-window or approximate pitch match is accepted. Differences
in staff/voice allocation are allowed, so a successful correspondence proves
sounding-note content, not identical engraving. Grace realization, repeat paths,
notes spanning crop boundaries and importer differences can still cause false
negatives. Zero exact matches does not prove alignment is impossible. The search
defaults to at most 64 XML bars; increase `--max-xml-bars` explicitly if required.
Performance MIDI is not accepted as a notated score.

## Live HPC verification

Use the project's Python 3.10–3.12 environment with music21 >=9.1,<10. This is a
CPU-only audit; it loads no model or embedding matrix. First run a small pilot
from an allocated CPU session. No new GPU allocation is needed.

```bash
export PIANO_CLAMP_CORPUS_ROOT=/home/student/w/wshelor/share/datasets/classical-performance-corpus
python scripts/audit_score_correspondence.py \
  --corpus-root "$PIANO_CLAMP_CORPUS_ROOT" \
  --bundle /home/student/w/wshelor/share/piano-clamp-runs/embeddings/passages \
  --output-dir /share/users/student/w/wshelor/piano-clamp-runs/chopin_xml_correspondence_pilot \
  --limit 3
```

The default composer filter is Chopin. The default upstream directory is
`<corpus-root>/sources/asap-dataset`; use `--upstream-root` if checksum-pinned XML
originals live elsewhere. An ACPAS source is eligible only if its actual bytes
match a pinned MIDI checksum. A composition name alone cannot authorize a link.

Inspect `correspondences.csv` and `summary.json` before expanding the pilot. A
full audit uses a separate output directory and omits `--limit`. Add
`--extract-features` to write **separate** `verified_features.csv` and per-passage
feature sidecars for unique verified matches. Existing feature CSVs, source
scores and embedding bundles remain untouched. The separate output preserves
original passage IDs and includes explicit XML coordinates and source hashes;
do not replace original MIDI bar coordinates with those XML positions silently.

Checkpoints reuse matching inputs and invalidate changed prepared bytes, sources,
bundle metadata/table, matcher, cropping or feature-extractor code. Use
`--retry-unresolved` to retry recorded unsuccessful matches. Review outputs before
joining the new sidecar features into an analysis. These commands do not alter
embedding artifacts, so an embedding inventory refresh is unnecessary.

For any later workflow that changes embeddings, the final step must refresh the
inventory and commit its lightweight files, per `AGENTS.md`.

## Repeat the upstream-only pilot

Obtain the 18 originals at the revision in
`reports/research/asap_musicxml_audit/download_manifest.json`, retaining their
relative `Chopin/...` paths. The probe checks every checksum before writing:

```bash
python scripts/probe_asap_score_correspondence.py \
  --upstream-root /path/to/pinned/asap-files \
  --output reports/research/asap_musicxml_audit/correspondence_pilot.json
```

The probe materializes its simulated passages in a temporary directory and never
publishes them as proof about existing HPC passage IDs. The remaining unresolved
cases need explicit score-time/note alignment that accounts for ornament
realization and MIDI-import quantization, with a reviewed correspondence manifest
before any feature-to-embedding joins.

## Verification

```bash
python -m pytest tests/test_corpus_coverage.py tests/test_score_correspondence.py \
  tests/test_xml_expansion.py tests/test_xml_expansion_validation.py
```

The broader existing `tests/test_features.py` includes an official CLaMP
preprocessing integration test. This checkout lacks
`vendor/clamp3/preprocessing/abc/batch_interleaved_abc.py`, so that integration
test cannot run here; the independent feature-extraction tests can run.
