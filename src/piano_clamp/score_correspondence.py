"""Verify MIDI-derived prepared passages against unique, original XML windows.

The matcher is deliberately strict. It allows changed bar grids and staff/voice
assignment, but never drops notes, grace notes, or timing differences to force a
match. Successful matches are correspondences, not embedding replacements.
"""
from __future__ import annotations

import bisect
import json
import tempfile
from pathlib import Path

from .corpus_coverage import digest, read_csv
from .prepare import crop_musicxml, mxl_musicxml

TICKS = 960
MATCHER = "unique-xml-window-pitched-events-ties-duration-v1-960"


def require_music21():
    import music21
    version = tuple(int(v) for v in music21.__version__.split(".")[:2])
    if not (version >= (9, 1) and version < (10, 0)):
        raise ValueError(f"alignment requires project-supported music21 >=9.1,<10; found {music21.__version__}")
    return music21


def signature(score):
    """Canonical sounding notes, retaining multiplicity, timing, grace and silence.

    Tie chains are consolidated inside each part before discarding staff/voice
    assignments. Leading silence and the final duration are not normalized away.
    """
    music21 = require_music21()
    tied = score.stripTies(inPlace=False)
    events = []
    for event in tied.flatten().notes:
        if not isinstance(event, (music21.note.Note, music21.chord.Chord)):
            raise ValueError("unsupported non-pitched note event")
        onset = round(float(event.offset) * TICKS)
        duration = round(float(event.quarterLength) * TICKS)
        for pitch in event.pitches:
            if float(pitch.ps) != round(float(pitch.ps)):
                raise ValueError("microtonal event cannot be matched as MIDI pitch")
            events.append((onset, int(pitch.midi), duration, bool(event.duration.isGrace)))
    return tuple(sorted(events)), round(float(score.highestTime) * TICKS)


def parse_xml(raw: bytes):
    music21 = require_music21()
    return music21.converter.parseData(raw.decode("utf-8-sig"), format="musicxml")


class XMLWindowIndex:
    """Parse a source once; only materialize windows with matching event signatures."""

    def __init__(self, path: Path):
        music21 = require_music21()
        self.sha256 = digest(path)
        self.raw = mxl_musicxml(path.read_bytes()) if path.suffix.lower() == ".mxl" else path.read_bytes()
        score = parse_xml(self.raw)
        parts = list(score.parts)
        if not parts:
            raise ValueError("XML has no score parts")
        grids = [[round(float(m.offset) * TICKS) for m in part.getElementsByClass(music21.stream.Measure)] for part in parts]
        if not grids[0] or any(grid != grids[0] for grid in grids[1:]):
            raise ValueError("XML parts have inconsistent positional measure grids")
        self.events, total = signature(score)
        self.boundaries = grids[0] + [total]
        if any(a >= b for a, b in zip(self.boundaries, self.boundaries[1:])):
            raise ValueError("XML measure offsets are not strictly increasing")
        self.onsets = [e[0] for e in self.events]

    def find(self, prepared_signature, *, max_xml_bars: int = 64):
        wanted, duration = prepared_signature
        if not wanted or duration <= 0:
            return []
        ends = {offset: index for index, offset in enumerate(self.boundaries)}
        matches = []
        for start, offset in enumerate(self.boundaries[:-1]):
            end = ends.get(offset + duration)
            if end is None or not 0 < end - start <= max_xml_bars:
                continue
            lo = bisect.bisect_left(self.onsets, offset)
            hi = bisect.bisect_left(self.onsets, offset + duration)
            candidate = tuple((o - offset, p, d, g) for o, p, d, g in self.events[lo:hi])
            if candidate != wanted:
                continue
            raw, _, _ = crop_musicxml(self.raw, start_index=start, window_bars=end - start)
            # Reparse the exact bytes the feature extractor will consume. Boundary
            # ties, pickups and crop context must agree too, not just global notes.
            if signature(parse_xml(raw)) == prepared_signature:
                matches.append((start + 1, end, raw))
        return matches


def load_bundle_records(bundle: Path):
    """Read lightweight provenance tables; do not load or mutate the matrix."""
    metadata_path = bundle / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    table = bundle / metadata["table_file"]
    rows = read_csv(table)
    if rows and not {"passage_id", "embedding_row", "content_hash"}.issubset(rows[0]):
        raise ValueError(f"bundle table lacks passage provenance fields: {table}")
    return rows, {"bundle": str(bundle), "metadata_sha256": digest(metadata_path),
                  "table_sha256": digest(table), "run_id": metadata.get("run_id", "")}


def verify_passage(row: dict, *, bundle: Path, source: Path, xml: Path,
                   expected_source_hash: str, expected_xml_hash: str,
                   index: XMLWindowIndex, max_xml_bars: int = 64,
                   source_score=None, resume_state=None):
    """Prove cached bytes -> source crop -> unique XML; fail closed at each link."""
    music21 = require_music21()
    if row.get("source_material") == "performance_midi":
        raise ValueError("performance MIDI is not a notated score source")
    if not expected_source_hash or digest(source) != expected_source_hash:
        raise ValueError("source MIDI checksum does not match pinned upstream source")
    if not expected_xml_hash or digest(xml) != expected_xml_hash:
        raise ValueError("XML checksum does not match pinned upstream source")
    if index.sha256 != expected_xml_hash:
        raise ValueError("XML window index does not match pinned XML bytes")
    state = resume_state if resume_state is not None else json.loads((bundle / ".resume/state.json").read_text())
    saved = state.get("record_status", {}).get(row["passage_id"], {})
    if saved.get("status") != "success" or not saved.get("prepared_path"):
        raise ValueError("successful prepared-cache provenance is unavailable")
    resume = (bundle / ".resume").resolve()
    prepared = (resume / saved["prepared_path"]).resolve()
    if resume not in prepared.parents:
        raise ValueError("prepared path escapes bundle resume directory")
    expected = row.get("content_hash", "")
    if not expected or saved.get("content_hash") != expected or digest(prepared) != expected:
        raise ValueError("prepared bytes do not match embedding table and resume hashes")
    if prepared.suffix.lower() not in {".xml", ".musicxml", ".mxl"}:
        raise ValueError("prepared passage must be a MIDI-derived XML window")
    prepared_score = music21.converter.parse(str(prepared), forceSource=True)
    wanted = signature(prepared_score)
    if source_score is None:
        source_score = music21.converter.parse(str(source), forceSource=True)
    start, end = int(row["bar_start"]), int(row["bar_end"])
    if start < 1 or end < start:
        raise ValueError("invalid original MIDI measure coordinates")
    source_crop = (source_score if row.get("passage_generation_method") == "complete_movement"
                   else source_score.measures(start, end))
    # Round-trip with the same exporter used by materialize_symbolic_passage.
    with tempfile.TemporaryDirectory() as temporary:
        crop = Path(temporary) / "source.musicxml"
        source_crop.write("musicxml", fp=str(crop))
        if signature(music21.converter.parse(str(crop), forceSource=True)) != wanted:
            raise ValueError("prepared passage differs from the pinned MIDI source crop")
    matches = index.find(wanted, max_xml_bars=max_xml_bars)
    if len(matches) != 1:
        reason = "no_exact_xml_window" if not matches else "ambiguous_xml_windows"
        return {"status": reason, "candidate_count": len(matches),
                "candidate_ranges": json.dumps([[s, e] for s, e, _ in matches])}, None
    xml_start, xml_end, raw = matches[0]
    return {"status": "verified", "candidate_count": 1,
            "xml_bar_start": xml_start, "xml_bar_end": xml_end,
            "prepared_sha256": expected, "source_midi_sha256": expected_source_hash,
            "xml_sha256": expected_xml_hash, "matched_note_count": len(wanted[0]),
            "duration_quarter_notes": wanted[1] / TICKS, "matcher": MATCHER}, raw
