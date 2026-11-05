#!/usr/bin/env python3
"""CPU-only correspondence audit; preserves all existing bundles and features."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from piano_clamp.corpus_coverage import digest, expand_path, write_csv
from piano_clamp.score_correspondence import (
    MATCHER, XMLWindowIndex, load_bundle_records, require_music21, verify_passage,
)
from piano_clamp.xml_expansion import normalize_composer


FIELDS = ["bundle", "passage_id", "work_id", "composer", "bar_start", "bar_end",
          "source_path", "xml_path", "status", "error", "candidate_count", "candidate_ranges",
          "xml_bar_start", "xml_bar_end", "prepared_sha256", "source_midi_sha256", "xml_sha256",
          "matched_note_count", "duration_quarter_notes", "matcher", "feature_path"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="append", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--upstream-root", help="Pinned ASAP files; defaults to corpus-root/sources/asap-dataset")
    parser.add_argument("--pin-manifest", default=str(ROOT / "reports/research/asap_musicxml_audit/download_manifest.json"))
    parser.add_argument("--output-dir", required=True, help="Separate audit output; must not be inside an embedding bundle")
    parser.add_argument("--limit", type=int, help="Pilot: at most this many MIDI passages per bundle")
    parser.add_argument("--max-xml-bars", type=int, default=64)
    parser.add_argument("--composer", default="Chopin", help="Composer filter; default Chopin for the nine audited gaps")
    parser.add_argument("--extract-features", action="store_true", help="Write separate feature sidecars for verified matches only")
    parser.add_argument("--retry-unresolved", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1 or args.max_xml_bars < 1:
        raise ValueError("limit and max-xml-bars must be positive")
    music21 = require_music21()
    corpus = expand_path(args.corpus_root, directory=True)
    upstream = expand_path(args.upstream_root, directory=True) if args.upstream_root else corpus / "sources/asap-dataset"
    if not upstream.is_dir():
        raise ValueError(f"missing upstream score directory: {upstream}")
    pin = expand_path(args.pin_manifest)
    pins = json.loads(pin.read_text())
    by_path = {r["path"]: r for r in pins["files"]}
    midi_pins = {r["sha256"]: r for r in pins["files"] if r["path"].endswith("midi_score.mid")}
    bundles = [expand_path(p, directory=True) for p in args.bundle]
    loaded = [(bundle, *load_bundle_records(bundle)) for bundle in bundles]
    output = expand_path(args.output_dir)
    for bundle in bundles:
        if output == bundle or bundle in output.parents or output in bundle.parents:
            raise ValueError("audit output must be separate from embedding bundles")
    if output == corpus or corpus in output.parents or output in corpus.parents:
        raise ValueError("audit output must be separate from the read-only corpus")
    # Preflight every selected metadata table before creating audit outputs.
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "checkpoints"
    cache.mkdir(exist_ok=True)
    module = ROOT / "src/piano_clamp/score_correspondence.py"
    version = {"matcher": MATCHER, "music21": music21.__version__, "module_sha256": digest(module),
               "runner_sha256": digest(Path(__file__)), "pin_manifest_sha256": digest(pin),
               "max_xml_bars": args.max_xml_bars, "extract_features": args.extract_features,
               "prepare_sha256": digest(ROOT / "src/piano_clamp/prepare.py"),
               "features_sha256": digest(ROOT / "src/piano_clamp/features.py")}
    results, indices, source_hashes, source_scores = [], {}, {}, {}
    for bundle, rows, provenance in loaded:
        state_path = bundle / ".resume/state.json"
        state_hash = digest(state_path) if state_path.is_file() else ""
        state = json.loads(state_path.read_text()) if state_hash else {}
        selected = [r for r in rows if str(r.get("embedding_row", "")).strip() and
                    normalize_composer(r.get("composer", "")) == normalize_composer(args.composer) and
                    Path(r.get("source_path") or r.get("score_path", "")).suffix.lower() in {".mid", ".midi"}]
        total = len(selected)
        if args.limit:
            selected = selected[:args.limit]
        print(f"{bundle.name}: auditing {len(selected)}/{total} MIDI-source passages", file=sys.stderr, flush=True)
        for number, row in enumerate(selected, 1):
            result = {f: row.get(f, "") for f in FIELDS}
            result["bundle"] = str(bundle)
            raw_source = row.get("source_path") or row.get("score_path", "")
            source = Path(raw_source)
            source = source if source.is_absolute() else corpus / source
            try:
                if source not in source_hashes:
                    source_hashes[source] = digest(source)
                source_hash = source_hashes[source]
                pinned_midi = midi_pins.get(source_hash)
                if not pinned_midi:
                    raise ValueError("source MIDI is not one of the nine checksum-pinned originals; no title-based substitution allowed")
                xml_relative = str(Path(pinned_midi["path"]).with_name("xml_score.musicxml"))
                pinned_xml = by_path[xml_relative]
                xml = upstream / xml_relative
                xml_hash = digest(xml)
                if xml_hash != pinned_xml["sha256"]:
                    raise ValueError(f"upstream XML checksum mismatch: {xml}")
                result["xml_path"] = str(xml)
                prepared_relative = state.get("record_status", {}).get(row["passage_id"], {}).get("prepared_path", "")
                prepared = (bundle / ".resume" / prepared_relative).resolve()
                if (bundle / ".resume").resolve() not in prepared.parents:
                    raise ValueError("missing or unsafe prepared-cache path")
                key = hashlib.sha256(json.dumps({"row": row, "provenance": provenance, "version": version,
                      "source": source_hash, "xml": xml_hash, "state": state_hash,
                      "prepared": digest(prepared)}, sort_keys=True).encode()).hexdigest()
                checkpoint = cache / f"{key}.json"
                saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else None
                sidecar_ok = not args.extract_features or (saved and saved.get("feature_path") and Path(saved["feature_path"]).is_file())
                if saved and sidecar_ok and (saved["status"] == "verified" or not args.retry_unresolved):
                    result = saved
                else:
                    if xml not in indices:
                        indices[xml] = XMLWindowIndex(xml)
                    if source not in source_scores:
                        source_scores[source] = music21.converter.parse(str(source), forceSource=True)
                    verified, window = verify_passage(row, bundle=bundle, source=source, xml=xml,
                        expected_source_hash=source_hash, expected_xml_hash=xml_hash,
                        index=indices[xml], max_xml_bars=args.max_xml_bars,
                        source_score=source_scores[source], resume_state=state)
                    result.update(verified)
                    if window is not None and args.extract_features:
                        from piano_clamp.features import extract_musicxml_features
                        import tempfile
                        with tempfile.TemporaryDirectory() as temporary:
                            path = Path(temporary) / "matched.musicxml"
                            path.write_bytes(window)
                            features = extract_musicxml_features(path)
                        feature_path = cache / f"{key}.features.json"
                        feature_path.write_text(json.dumps({"passage_id": row["passage_id"],
                            "work_id": row.get("work_id", ""), "correspondence": result,
                            "features": features}, indent=2) + "\n")
                        result["feature_path"] = str(feature_path)
                    temporary = checkpoint.with_suffix(".tmp")
                    temporary.write_text(json.dumps(result, indent=2) + "\n")
                    temporary.replace(checkpoint)
            except (ValueError, OSError, KeyError, music21.exceptions21.Music21Exception) as exc:
                result.update(status="unverified", error=str(exc))
            results.append(result)
            if number == 1 or number % 25 == 0 or number == len(selected):
                print(f"{bundle.name}: {number}/{len(selected)}; {dict(Counter(r['status'] for r in results))}", file=sys.stderr, flush=True)
    write_csv(output / "correspondences.csv", results, FIELDS)
    write_csv(output / "verified_correspondences.csv", [r for r in results if r["status"] == "verified"], FIELDS)
    if args.extract_features:
        feature_rows = []
        for r in results:
            if r.get("status") == "verified" and r.get("feature_path"):
                payload = json.loads(Path(r["feature_path"]).read_text())
                feature_rows.append({**r, **payload["features"]})
        from piano_clamp.features import FEATURE_FIELDS
        write_csv(output / "verified_features.csv", feature_rows, FIELDS + list(FEATURE_FIELDS))
    summary = {"scope": "pilot" if args.limit else "all MIDI-source successful rows for the selected composer in supplied bundle tables",
               "composer": args.composer,
               "version": version, "bundles": [p for _, _, p in loaded],
               "statuses": dict(Counter(r["status"] for r in results)),
               "notes": ["A verified row proves sounding-note correspondence, not identical engraving or interpretation.",
                         "No existing embedding, source score, or feature table was modified.",
                         "Zero exact matches is not proof that two scores cannot be aligned."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
