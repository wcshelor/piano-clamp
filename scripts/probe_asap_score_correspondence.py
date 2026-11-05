#!/usr/bin/env python3
"""Repeatable upstream-only pilot; never certifies existing HPC passage IDs."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from piano_clamp.corpus_coverage import digest, expand_path
from piano_clamp.score_correspondence import MATCHER, XMLWindowIndex, require_music21, verify_passage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--pin-manifest", default=str(ROOT / "reports/research/asap_musicxml_audit/download_manifest.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    music21 = require_music21()
    root = expand_path(args.upstream_root, directory=True)
    pin = expand_path(args.pin_manifest)
    manifest = json.loads(pin.read_text())
    pins = {r["path"]: r["sha256"] for r in manifest["files"]}
    for relative, checksum in pins.items():
        if digest(root / relative) != checksum:
            raise ValueError(f"checksum mismatch: {relative}")
    report = {"scope": "upstream-only simulated passages; not HPC cache verification",
              "revision": manifest["revision"], "music21": music21.__version__, "matcher": MATCHER,
              "pin_manifest_sha256": digest(pin), "samples": []}
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary)
        prepared_dir = bundle / ".resume/prepared"
        prepared_dir.mkdir(parents=True)
        for relative in sorted(p for p in pins if p.endswith("midi_score.mid")):
            source = root / relative
            xml_relative = str(Path(relative).with_name("xml_score.musicxml"))
            xml = root / xml_relative
            source_score = music21.converter.parse(str(source), forceSource=True)
            index = XMLWindowIndex(xml)
            # Same label-based MIDI crops as the embedding materializer. The shortest
            # part bounds sampling, matching the earlier upstream audit's policy.
            count = min(len(p.getElementsByClass("Measure")) for p in source_score.parts)
            for width in (4, 8, 16):
                for start in sorted({1, max(1, (count - width) // 2 + 1), max(1, count - width + 1)}):
                    end = start + width - 1
                    prepared = prepared_dir / "probe.musicxml"
                    try:
                        source_score.measures(start, end).write("musicxml", fp=str(prepared))
                        checksum = digest(prepared)
                        state = {"record_status": {"probe": {"status": "success", "content_hash": checksum,
                                "prepared_path": "prepared/probe.musicxml"}}}
                        (bundle / ".resume/state.json").write_text(json.dumps(state))
                        row = {"passage_id": "probe", "bar_start": start, "bar_end": end, "content_hash": checksum,
                               "source_material": "score", "passage_generation_method": "upstream_probe"}
                        result, _ = verify_passage(row, bundle=bundle, source=source, xml=xml,
                            expected_source_hash=pins[relative], expected_xml_hash=pins[xml_relative],
                            index=index, source_score=source_score, resume_state=state)
                    except (ValueError, music21.exceptions21.Music21Exception) as exc:
                        result = {"status": "unverified", "error": str(exc)}
                    # Simulated cache bytes are deliberately not published as proof
                    # about any existing embedding row.
                    result.pop("prepared_sha256", None)
                    report["samples"].append({"work": str(Path(relative).parent),
                                              "midi_bar_start": start, "midi_bar_end": end, **result})
            print(f"{Path(relative).parent}: {dict(Counter(r['status'] for r in report['samples'] if r['work'] == str(Path(relative).parent)))}", file=sys.stderr, flush=True)
    report["statuses"] = dict(Counter(r["status"] for r in report["samples"]))
    output = expand_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["statuses"]))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
