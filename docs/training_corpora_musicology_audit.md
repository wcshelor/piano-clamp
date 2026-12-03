# CLaMP Training-Corpus Musicology Audit

## Purpose

This mini-project investigates what can be recovered and analyzed from the symbolic music datasets described in the CLaMP papers, with particular attention to classical music coverage and the musical properties of any recoverable material. The work should run on the HPC. Raw datasets and derived corpus-scale tables belong in HPC dataset/run storage, not in this Git repository and not on a local workstation.

The intended outcomes are:

1. a sourced account of what each dataset is, what is available, and under what terms;
2. an auditable inventory of files and metadata actually obtained;
3. reproducible, documented cleaning that can be compared with published methods;
4. descriptive statistics and musicological feature analyses for the recoverable corpus and clearly defined subsets; and
5. an explicit account of coverage gaps, uncertainty, and likely sampling biases.

This is a corpus audit, not an attempt to recreate the original training set exactly or infer a complete classical-music percentage from incomplete metadata.

## Dataset identity and current evidence

### Million MIDI Dataset (MusicBERT MMD)

The relevant dataset is the **Million-MIDI Dataset described by Zeng et al. (2021) for MusicBERT**. The paper reports 1,524,557 MIDI files after cleaning and deduplication. It says files were crawled from various websites, malformed or blank files were removed, and deduplication used fingerprints retaining instrument and pitch information in encoded sequences.

The MusicBERT project page now links to “some processed datasets.” This must be inspected to establish exactly what is available; it does not establish that the complete original MIDI corpus is downloadable. The paper does not give a dependable genre distribution or classical-music percentage for the full corpus.

**Name collision:** this is not the 436,631-file MetaMIDI Dataset by Ens and Pasquier (also abbreviated MMD). Do not use MetaMIDI statistics as though they describe MusicBERT's Million-MIDI Dataset. MetaMIDI can be considered as a separate supplemental source if its provenance and terms fit the project.

### WebMusicText (WebMT)

The original CLaMP paper describes WebMT as 1,448,750 score–text pairs collected from the web. Scores were in formats such as MusicXML, LilyPond, and ABC, standardized to ABC. Natural-language material such as titles, composer names, and lyrics was removed from the score encoding to reduce leakage. Paired English text came from associated metadata or user comments. The paper describes material from monophonic folk music to polyphonic orchestral music, but gives no reliable classical share.

The public CLaMP release clearly exposes WikiMusicText (WikiMT), a 1,010-piece evaluation set sourced from Wikifonia; this is not the full WebMT training corpus. The CLaMP 3 paper reports a smaller retained WebMT-derived ABC–text subset in its curated training data, and the M4-RAG dataset page describes symbolic-text data as internal. Verify current access and terms before planning full-corpus work.

### CLaMP 3 scope

CLaMP 3 reports a curated 2.31-million-entry music–text dataset assembled from symbolic and audio sources. The paper reports approximately 0.58 million ABC–text pairs from WebMT, 0.17 million MIDI–text pairs from the Million-MIDI Dataset, and 1.56 million audio–text pairs. These are curated pair counts, not evidence that all underlying source files or annotations are downloadable. This project initially focuses on symbolic sources; audio is a later scope because of storage, licensing, and feature-extraction costs.

## Governing principles

- **Verify before downloading.** Record official source URLs, version/date, access method, license or terms, and whether research use, HPC storage, transformation, redistribution, or derived features are allowed. If a dataset is not openly released, do not reconstruct it through unapproved scraping or access-control workarounds. Contact authors or rights holders if needed.
- **Preserve originals.** Keep downloads immutable and read-only. Put cleaned files and derived tables in separate versioned output directories. Never edit upstream data in place.
- **Separate facts from inference.** Keep source-provided metadata distinct from inferred composer, title, genre, period, or work matches. Every inferred label needs a method, confidence/status, and provenance.
- **Make exclusions countable.** Every filtering stage reports input, retained, excluded, and unresolved counts with reason codes. Preserve records for malformed, empty, duplicate, unsupported, and ambiguous entries.
- **Avoid false precision.** Report the identifiable subset and uncertainty. Missing metadata is not evidence that a work is non-classical.
- **Do not conflate corpus analysis with model training.** The audit describes a released source corpus; it cannot establish exact inputs or sampling weights for a checkpoint unless the authors provide those details.
- **Use CPU for audits and symbolic feature extraction.** Request GPU only for a specific measured workload that benefits from it. Follow [HPC resource sizing](hpc_resource_requests.md).

## HPC storage layout

Choose an agreed path before transfer. Prefer an external dataset location separate from embedding output and the Git checkout. Example layout (paths are placeholders until confirmed on the cluster):

```text
$CORPUS_AUDIT_ROOT/
  sources/
    musicbert_mmd/<release-or-download-date>/raw/
    webmt/<release-or-download-date>/raw/
    metamidi_optional/<release-or-download-date>/raw/
  manifests/
    source_files.csv
    deduplication.csv
    identification.csv
  derived/
    musicbert_mmd/<pipeline-version>/
    webmt/<pipeline-version>/
  reports/
    access_and_license.md
    preflight.json
    cleaning_summary.json
    coverage_summary.json
    feature_summary.json
  logs/
```

Do not put raw files, large feature tables, or downloaded archives in Git. Commit scripts, documentation, and appropriately small aggregate reports only; no restricted source content. The embedding inventory rule in `AGENTS.md` remains required for workflows affecting embeddings. This audit should not create or mutate embeddings unless a separate embedding workflow is explicitly added.

## Staged workflow

### Stage 0: access and artifact preflight

Create a source register before bulk transfer. For each dataset, record canonical name/acronym (distinguishing the two MMDs), paper/repository/dataset URLs and access date, availability of original/processed files and metadata, license/terms, archive and uncompressed sizes, checksum availability, and whether source-file manifest/site attribution is supplied.

Use a CPU-only preflight to verify target filesystem capacity, permissions, approved-source connectivity, checksums, and that output is outside the Git checkout. Stop with an actionable report if access, terms, disk space, or source identity is unclear. Do not reserve a GPU.

### Stage 1: resumable acquisition and immutable inventory

For approved public artifacts, use the publisher's or authors' documented download method. Resume transfers where possible and verify published checksums; otherwise calculate and record SHA-256. Preserve original archives and checksums. Extract into versioned raw directories without overwriting existing content.

Produce `source_files.csv`, one row per file or archive member, with dataset/release, relative path, byte size, checksum, extension, source URL/archive member, source-provided identifiers, and transfer/verification status. The process must be restartable and must not silently treat partial downloads as complete.

### Stage 2: reproduce and extend cleaning

Implement cleaning as independently selectable stages that preserve raw inputs and write manifests rather than delete files:

1. inventory file types and archive integrity;
2. parse MIDI/ABC/XML with parser name/version;
3. classify parse failures, zero-note/blank files, truncated files, and unsupported formats;
4. reproduce published cleaning where sufficiently specified;
5. deduplicate exact bytes by checksum;
6. separately test musical-content deduplication with configurable normalization and thresholds;
7. compare replicated counts/method with the paper and document irreproducible steps.

For Million-MIDI deduplication, the paper's instrument-plus-pitch fingerprint is not a complete executable specification. Document how tracks, channels, programs, pitch sequences, ordering, rests, and repeated notes are represented. Compare exact-byte duplicates, normalized note-event duplicates, and a paper-inspired instrument/pitch fingerprint. Do not call a variant an exact reproduction unless the original encoding and fingerprint details are confirmed.

Output a stable file ID, source checksum, parser result, content fingerprint(s), duplicate-cluster ID, representative-selection rule, and exclusion reason(s) for every source item. Preserve all-source and deduplicated views.

### Stage 3: metadata normalization and classical-work identification

Keep source metadata in raw columns and create separate normalized fields. Normalize Unicode, whitespace, case, common separators, and known aliases without discarding originals. Match composer, title, and (where possible) work/catalogue number against documented reference sources. Use exact/high-confidence rules first, then fuzzy candidate generation followed by review. Store candidate scores and statuses such as `exact`, `high_confidence`, `manual_confirmed`, `ambiguous`, and `unmatched`.

Add broad labels only with explicit provenance: composer/work identity and catalogue number; historical period and its periodization convention; genre/style and source; instrumentation/ensemble and whether source-provided or parsed; region/language when meaningful; and score/MIDI source, notation type, and likely arrangement/performance status.

Do not infer “classical” from a composer name alone without ambiguity checks: composers may appear as arrangements, covers, MIDI transcriptions, or namesakes. Treat genre tags as noisy labels and retain their source.

### Stage 4: deterministic musicological descriptors

Start with features computable reliably from symbolic data. For MIDI, candidates include duration, tempo and meter, note count/density, pitch/register range and pitch-class distribution, melodic interval/contour distributions, inter-onset intervals and rhythmic values, syncopation proxies, polyphony/overlap, tracks and instrument families, repeated n-gram/motif statistics, coarse tonal profiles/key estimates with confidence, and defined texture proxies.

For score-oriented ABC/MusicXML, add score-specific features where parsing is reliable: key/meter signatures, voices/staves, rests, ornaments, explicit articulation/dynamics, and notation density. Keep MIDI-derived and score-derived definitions separate when representation semantics differ.

Every feature needs a written definition, units, valid range, missingness behavior, parser dependency, and hand-checkable examples. Validate calculations on known pieces before full-corpus extraction. Do not label a computational proxy as a musicological construct without validation.

### Stage 5: descriptive and comparative analyses

Prioritize descriptive results: dataset and stage-wise counts, parse success, duplicate rates, metadata coverage and missingness; distributions of musical descriptors; composer/period/genre/instrument/format coverage among identified records; comparisons of identified classical subsets with the broader corpus; and sensitivity analyses under alternative deduplication, metadata matching, and feature definitions.

Use works/compositions as the inferential unit when multiple files or passages represent one work. Report denominators and uncertainty. Avoid treating every MIDI file as an independent composition when duplicates, arrangements, movements, or performances create dependencies. Label exploratory multiple testing and correct it or present results descriptively.

### Stage 6: optional relation to CLaMP behavior

Only after source-data access and corpus audit are stable, consider embedding the recoverable approved subset with the repo's pinned checkpoint. Keep embeddings and analyses in the existing run/embedding workflow, not the source tree. Compare model behavior against symbolic features using held-out works, work-level grouping, negative controls, and controlled score transformations where practical. This is separate and must follow the embedding inventory refresh requirement.

## Suggested scripts and contracts

Implement small commands with machine-readable outputs and clear preflight/dry-run modes:

| Script | Responsibility | Output |
| --- | --- | --- |
| `scripts/audit_training_corpus_access.py` | Validate source register, terms, paths, free space, and release metadata; no downloads | `preflight.json` and readable report |
| `scripts/download_training_corpus.py` | Resumable transfer of approved URLs; checksum/archive verification | Immutable raw archive and transfer manifest |
| `scripts/inventory_training_corpus.py` | Stable inventory of archive members/files, checksums, sizes, formats | `source_files.csv` |
| `scripts/clean_training_corpus.py` | Parse validation, blank/malformed reporting, exact and musical deduplication variants | Cleaned manifest, duplicate clusters, exclusions |
| `scripts/identify_classical_works.py` | Normalize metadata and match configured reference catalogues; emit review queue | Identification table and unresolved candidates |
| `scripts/extract_training_corpus_features.py` | CPU feature extraction, resumable by file checksum and feature version | Feature and failure tables |
| `scripts/analyze_training_corpus.py` | Coverage, feature distributions, sensitivity analyses | Aggregate tables/plots and analysis metadata |

Do not build all of these at once. Start with source register, preflight, and inventory. Add download support only after access and terms are confirmed; add cleaning and feature extraction only for formats actually obtained. Reuse existing project feature code only where definitions apply; do not silently change the current CPC feature contract. Put corpus-specific features in a separate module or namespace and document shared code.

All commands should accept explicit `--corpus-root` and `--output-root` (no hidden HPC path default), dataset selection and source register, deterministic ordering/stable IDs, a `--limit` or sample/pilot mode, bounded CPU parallelism, resume based on checksums and stage/version provenance, atomic writes, and actionable early errors before expensive processing.

## HPC execution plan

1. Run lightweight source-register/path/capacity preflight on a login node only if cluster policy permits; otherwise use a small CPU allocation.
2. Transfer approved public artifacts using the cluster's recommended method. Avoid long login-node downloads; use a transfer node or short CPU job if required.
3. Run inventory and representative parser/feature pilots as CPU jobs.
4. Measure runtime, peak RSS, I/O, archive size, and failure rate before sizing full extraction. Request the smallest practical allocation with evidence and safety margin.
5. Chunk long jobs by stable file-ID ranges or manifest partitions; write atomic per-chunk outputs and resumable status.
6. Merge and validate outputs in a CPU job. Compare rows to source inventory and ensure each eligible file has exactly one terminal status.
7. Keep raw source and derived corpus tables on approved HPC storage; commit code, methods, and small aggregate reports only.

No GPU is needed for acquisition, parsing, deduplication, catalogue matching, or deterministic feature extraction. If CLaMP embedding is added, inventory compatible artifacts and validate inputs on CPU before submitting a GPU job. Follow `AGENTS.md` for inventory refresh as the final step of any workflow that changes embedding artifacts.

## Initial milestone and agent handoff

The first agent task should be a **read-only release and environment audit**, not bulk download or feature extraction. It should:

1. inspect official MusicBERT, CLaMP, CLaMP 3, and dataset-release pages;
2. list exact downloadable artifacts, sizes, formats, checksums, and licenses;
3. distinguish original source data, processed model inputs, and benchmarks;
4. verify HPC reachability and identify approved storage without copying files;
5. report conflicts between paper counts and released artifacts;
6. recommend the smallest viable first subset and CPU pilot; and
7. update this document with verified facts and unresolved questions.

After review, implement a preflight and inventory-only tool against confirmed releases. Do not claim full MMD or WebMT acquisition merely because a processed release or evaluation benchmark is available.

## Phase 1 source and access dossier

Access date for all web checks in this section: 2026-11-16 (local date; re-verify before acquisition). URLs are official/primary sources unless noted.

### 1. MusicBERT Million-MIDI Dataset (MMD) — Zeng et al. (2021)

What the paper says:

- MusicBERT pre-trains on the Million-MIDI Dataset (MMD), reported as 1,524,557 MIDI files and 2,075 million notes after cleaning/deduplication, versus 148,403 songs for LMD after the same process (Zeng et al. 2021, ACL Findings, Table 2; arXiv:2106.05630, section 3.4).
- Assembly: crawl a large amount of music files; remove malformed or blank files; convert to OctupleMIDI encoding; deduplicate using a fingerprint that omits all elements except instrument and pitch, then hashes the remaining sequence. Genres named include Rock, Electronic, Rap, Jazz, Latin, and Classical, but no dependable genre distribution or classical percentage is given.
- The paper does not provide a download URL or license for MMD.

What is available today:

- The official MusicBERT page documents preparing **LMD-full** (not MMD) for pre-training, running `preprocess.py`, and binarizing `lmd_full_data_raw` into `lmd_full_data_bin` (https://microsoft.github.io/muzic/musicbert/, section 1.1). It also links to "model checkpoints and some processed datasets" through a Google Drive folder (`https://drive.google.com/drive/folders/1aGcEB3qZoJ_ZE4qqmrrs6-JAp3z1vkE4?usp=sharing`).
- The Google Drive folder contents and terms could not be verified in this audit (folder requires interactive Google access; no file listing, size, checksum, or license was obtainable without an account). It must not be described as the complete Million-MIDI corpus.
- Official checkpoints are hosted on `msramllasc.blob.core.windows.net` (`checkpoint_last_musicbert_small.pt`, `checkpoint_last_musicbert_base.pt`), but those are model weights, not the corpus.

Conclusion: MMD full is **unavailable/unverified**. The only verified public symbolic source directly documented by the MusicBERT project is LMD-full (below). Do not use MetaMIDI counts as MMD counts.

### 2. Lakh MIDI Dataset (LMD-full / LMD-matched) — Raffel (2016)

This is a separate, verified public dataset and an optional upstream source, not MusicBERT's MMD.

- Official page: https://colinraffel.com/projects/lmd/
- LMD-full: 176,581 deduplicated MIDI files; URL `http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz`; HEAD Content-Length 1,768,163,879 bytes; license CC-BY 4.0. Published MD5 `2536ce3fd2cede53ddaa264f731859ab` and SHA-256 `6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b` are recorded in MusPy's LMD metadata (secondary source; verify against downloaded bytes).
- LMD-matched: 45,129 files; URL `http://hog.ee.columbia.edu/craffel/lmd/lmd_matched.tar.gz`; HEAD Content-Length 1,407,072,670 bytes; no published checksum found on the official page.
- LMD's own cleaning is MD5 deduplication; invalid/corrupt files may remain. MusicBERT applies further cleaning and reports 148,403 songs.
- Terms: CC-BY 4.0, attribution required. Network/hosting limitation: plain HTTP mirror; verify checksums. Large archive (~1.65 GiB) but publicly downloadable.

### 3. WebMusicText (WebMT) — Wu et al. (2023)

What the paper says:

- WebMT contains 1,448,750 score-text pairs crawled from the web (CLaMP, ISMIR 2023, section 2.3).
- Scores are in score-oriented formats such as MusicXML, LilyPond, and ABC, standardized to MusicXML then ABC; natural-language content (titles, composers, lyrics) is removed from the ABC to reduce leakage.
- Paired English text comes from metadata or user comments.
- Described as diverse, from monophonic folk music to polyphonic orchestral music; no reliable classical share.

Availability:

- WebMT itself is **not publicly released**. No official download URL, archive, size, or checksum was found.
- CLaMP 3 reports only 0.58 million ABC-text pairs from WebMT in its curated M4-RAG data, not the full 1.448 million.
- Treat any small processed release or benchmark as partial, not the full training corpus.

### 4. WikiMusicText (WikiMT) — CLaMP evaluation set

- WikiMT is the CLaMP evaluation set, not the WebMT training corpus.
- Official release: https://huggingface.co/datasets/sander-wood/wikimusictext, license CC-BY-NC 4.0.
- Public file `wikimusictext.jsonl`: 1,010 rows, 414,908 bytes, SHA-256 `cb6e0e54783d05f6b888beb5067d529ac7e2dd896e40839dbe060fe0020afeeb`. Fields are title, artist, genre, text only; no ABC scores are in this release.
- The CLaMP README documents reconstructing scores from the separate Wikifonia MusicXML corpus via `xml2abc.py`; that third-party source and its terms are not verified here and may involve copyright uncertainty. Do not treat WikiMT metadata as the score corpus.
- WikiMT-X (`https://huggingface.co/datasets/sander-wood/wikimt-x`, `wikimt-x-public.jsonl`, 3,875,173 bytes, CC-BY-NC 4.0) is an enhanced public release containing ABC leadsheets and additional text fields; it is still benchmark-sized (1,000 rows), not the WebMT training corpus.

### 5. M4-RAG — Wu et al. (2025)

- Hugging Face: https://huggingface.co/datasets/sander-wood/m4-rag, license CC-BY-NC-ND 4.0, total size 16.1 GB.
- Access is gated: requires a Hugging Face account linked to a non-commercial institutional email and manual review.
- Contains 2.31 million music-text pairs: 1.56 million audio-text pairs available for research only; 0.75 million symbolic-text pairs are internal and not publicly available.
- It is a processed/curated release with RAG-generated metadata, not the original WebMT or MMD files, and must not be described as the full training corpus.

### 6. MetaMIDI — Ens and Pasquier (2021) (optional supplemental only)

- MetaMIDI is a separate dataset of 436,631 MIDI files; it is not MusicBERT's Million-MIDI Dataset.
- Project page: https://www.metacreation.net/projects/metamidi-dataset; Zenodo records https://zenodo.org/records/5142664 (v1.0.1) and https://zenodo.org/records/5142622 (v1.0.0), restricted, 1.7 TB.
- Terms: research use only (data mining/machine learning), requires name, institutional affiliation, contact information, project name/location, and non-redistribution acknowledgement; access via Zenodo form.
- Optional supplemental source only; do not substitute its counts/statistics for MMD.

### Discrepancies recorded

- Paper MMD count 1,524,557 files versus no public full release; official page documents LMD-full, not MMD.
- Paper WebMT count 1,448,750 pairs versus no public full release; CLaMP 3 uses only 0.58 million ABC-text pairs from WebMT.
- CLaMP abstract says 1.4 million music-text pairs; CLaMP 3 reports 2.31 million total pairs across symbolic and audio sources.
- WikiMT is described as 1,010 ABC lead sheets, but the public Hugging Face release contains metadata only; scores require a separate Wikifonia acquisition with unverified terms.

### Recommendation for smallest useful first acquisition

1. Run preflight only (no download) on LMD-full and WikiMT metadata, because both have verified public HTTP URLs and known licenses.
2. If approved after review, pilot-download LMD-full (~1.65 GiB) as the first corpus acquisition; it is the only public artifact large enough to support Million-MIDI-adjacent analysis while its CC-BY 4.0 terms are clear.
3. Keep M4-RAG as a later, gated, manual-approval source; do not acquire until institutional access is granted.
4. Keep MetaMIDI optional and restricted; request access only if supplemental MIDI coverage is needed.
5. Do not attempt full WebMT or MMD acquisition; neither is publicly released.

## Source register format

The reviewed source register is a YAML or JSON file with a top-level `sources` list (see `configs/training_corpus_sources.example.yaml`). Each entry should contain:

- `source_id`, `canonical_name`, `acronym`
- `category`, `paper_reference`
- `source_url`, `artifact_url`
- `artifact_name`, `release`, `format`
- `published_size_bytes`, `published_sha256`, `published_md5`
- `license`, `access_status`, `artifact_scope`
- `approval_status`, `requires_manual_approval`
- `download_method`, `supports_resume`
- `notes`, `evidence`

Allowed `access_status`: `verified_public`, `restricted_manual`, `gated_terms`, `inaccessible`, `unavailable`, `unknown`.
Allowed `approval_status`: `unreviewed`, `approved`, `rejected`.

Approval rule: set `approval_status: approved` only after checking the official source, terms, artifact identity, and (where published) checksums. Restricted/gated sources also require `requires_manual_approval: true` and must remain unapproved until access is actually granted. The example register marks every source `unreviewed`; no source is approved by default.

## HPC acquisition commands

Preflight (no download):

```bash
python scripts/audit_training_corpus_access.py \
  --source-register configs/training_corpus_sources.example.yaml \
  --corpus-root "$CORPUS_AUDIT_ROOT/sources" \
  --output-root "$CORPUS_AUDIT_ROOT/reports" \
  --check-network
```

Dry run (selected public source):

```bash
python scripts/download_training_corpus.py \
  --source-register configs/training_corpus_sources.example.yaml \
  --corpus-root "$CORPUS_AUDIT_ROOT/sources" \
  --output-root "$CORPUS_AUDIT_ROOT/reports" \
  --source lakh_midi_full \
  --dry-run
```

Small pilot after explicit approval (edit register first):

```bash
python scripts/download_training_corpus.py \
  --source-register /path/to/reviewed_sources.yaml \
  --corpus-root "$CORPUS_AUDIT_ROOT/sources" \
  --output-root "$CORPUS_AUDIT_ROOT/reports" \
  --source lakh_midi_full \
  --limit 1
```

Resume after interruption:

```bash
python scripts/download_training_corpus.py \
  --source-register /path/to/reviewed_sources.yaml \
  --corpus-root "$CORPUS_AUDIT_ROOT/sources" \
  --output-root "$CORPUS_AUDIT_ROOT/reports" \
  --all-approved
```

Generate inventory:

```bash
python scripts/inventory_training_corpus.py \
  --corpus-root "$CORPUS_AUDIT_ROOT/sources" \
  --output-root "$CORPUS_AUDIT_ROOT/inventory"
```

Expected outputs:

- `preflight.json`, `access_report.md`
- `transfer_manifest.json`, `transfer_manifest.csv`
- `source_files.csv`, `source_files.json`, `inventory_errors.csv`, `inventory_report.md`
- `access_preflight_attempts.jsonl`, `download_attempts.jsonl`, `inventory_attempts.jsonl`
- Immutable archives under `sources/<source_id>/raw/`

Recovery:

- If preflight reports errors, fix the register, roots, permissions, or free space before downloading.
- If a download is interrupted, rerun the same command; `.part` files resume when the server supports range requests. Downloads flush every 8 chunks and do not fsync each chunk; completion is established by the atomic rename to the immutable destination.
- If a checksum mismatches, the bad bytes are deleted and the manifest records `checksum_mismatch`; investigate before retrying. Existing complete artifacts are never overwritten.
- If an archive is corrupt, inventory records `corrupt` and continues with other files.

## Primary references

- Zeng et al. (2021), [MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training](https://aclanthology.org/2021.findings-acl.70/).
- Official [MusicBERT project page](https://microsoft.github.io/muzic/musicbert/), including its current processed-dataset download link.
- Wu et al. (2023), [CLaMP: Contrastive Language-Music Pre-Training for Cross-Modal Symbolic Music Information Retrieval](https://archives.ismir.net/ismir2023/paper/000017.pdf).
- Official [CLaMP project page](https://ai-muzic.github.io/clamp/), describing released WikiMusicText evaluation data.
- Wu et al. (2025), [CLaMP 2](https://aclanthology.org/2025.findings-naacl.27/).
- Wu et al. (2025), [CLaMP 3](https://aclanthology.org/2025.findings-acl.133/).
- Official [CLaMP 3 repository](https://github.com/sanderwood/clamp3) and [M4-RAG dataset page](https://huggingface.co/datasets/sander-wood/m4-rag).
- Ens and Pasquier (2021), [Building the MetaMIDI Dataset](https://archives.ismir.net/ismir2021/paper/000022.pdf), for distinguishing the separate MetaMIDI corpus.
