import json
import csv
import subprocess
import sys
from pathlib import Path

import pytest
from music21 import meter, note, stream, tie

from piano_clamp.corpus_coverage import digest
from piano_clamp.score_correspondence import XMLWindowIndex, parse_xml, signature, verify_passage


def make_score(pitches):
    score, part = stream.Score(), stream.Part()
    for number, pitch in enumerate(pitches, 1):
        measure = stream.Measure(number=number)
        if number == 1:
            measure.insert(0, meter.TimeSignature("4/4"))
        measure.append(note.Note(pitch, quarterLength=4))
        part.append(measure)
    score.insert(0, part)
    return score


def test_unique_match_can_shift_measure_numbers(tmp_path):
    path = tmp_path / "original.musicxml"
    score = make_score([60, 62, 64])
    score.write("musicxml", fp=str(path))
    index = XMLWindowIndex(path)
    matches = index.find(signature(make_score([62])))
    assert [(s, e) for s, e, _ in matches] == [(2, 2)]
    assert signature(parse_xml(matches[0][2])) == signature(make_score([62]))


def test_repeated_content_is_ambiguous_and_wrong_timing_rejected(tmp_path):
    path = tmp_path / "original.musicxml"
    make_score([60, 62, 60]).write("musicxml", fp=str(path))
    index = XMLWindowIndex(path)
    assert len(index.find(signature(make_score([60])))) == 2
    score = make_score([62])
    score.parts[0].measure(1).notes[0].quarterLength = 3
    assert index.find(signature(score)) == []


def test_window_can_span_a_different_number_of_xml_bars(tmp_path):
    path = tmp_path / "original.musicxml"
    make_score([60, 62]).write("musicxml", fp=str(path))
    score, part = stream.Score(), stream.Part()
    measure = stream.Measure(number=1)
    measure.insert(0, meter.TimeSignature("8/4"))
    measure.append(note.Note(60, quarterLength=4))
    measure.append(note.Note(62, quarterLength=4))
    part.append(measure)
    score.insert(0, part)
    matches = XMLWindowIndex(path).find(signature(score))
    assert [(s, e) for s, e, _ in matches] == [(1, 2)]


def test_ties_match_sounding_duration_but_grace_and_leading_silence_do_not():
    score = make_score([60, 60])
    score.parts[0].measure(1).notes[0].tie = tie.Tie("start")
    score.parts[0].measure(2).notes[0].tie = tie.Tie("stop")
    events, duration = signature(score)
    assert events == ((0, 60, 8 * 960, False),)
    assert duration == 8 * 960
    grace = make_score([60])
    grace.parts[0].measure(1).insert(0, note.Note(62).getGrace())
    assert signature(grace) != signature(make_score([60]))
    silent = stream.Score()
    p = stream.Part()
    p.append(note.Rest(quarterLength=1))
    p.append(note.Note(60, quarterLength=4))
    silent.insert(0, p)
    assert signature(silent) != signature(make_score([60]))


def fixture(tmp_path):
    source, xml = tmp_path / "source.mid", tmp_path / "original.musicxml"
    score = make_score([60, 62, 64])
    score.write("midi", fp=str(source))
    score.write("musicxml", fp=str(xml))
    from music21 import converter
    crop = converter.parse(str(source), forceSource=True).measures(2, 2)
    bundle = tmp_path / "bundle"
    prepared = bundle / ".resume/prepared/p.musicxml"
    prepared.parent.mkdir(parents=True)
    crop.write("musicxml", fp=str(prepared))
    row = {"passage_id": "p", "bar_start": "2", "bar_end": "2", "content_hash": digest(prepared),
           "source_material": "score", "passage_generation_method": "fixed_4_bars_stride_2"}
    state = {"record_status": {"p": {"status": "success", "prepared_path": "prepared/p.musicxml", "content_hash": row["content_hash"]}}}
    (bundle / ".resume/state.json").write_text(json.dumps(state))
    return row, bundle, source, xml, prepared


def test_verifies_chain_and_rejects_tampered_prepared_bytes(tmp_path):
    row, bundle, source, xml, prepared = fixture(tmp_path)
    args = dict(bundle=bundle, source=source, xml=xml, expected_source_hash=digest(source),
                expected_xml_hash=digest(xml), index=XMLWindowIndex(xml))
    result, raw = verify_passage(row, **args)
    assert result["status"] == "verified"
    assert result["xml_bar_start"] == 2
    assert raw
    prepared.write_bytes(prepared.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="prepared bytes"):
        verify_passage(row, **args)


def test_rejects_changed_source_and_performance_midi(tmp_path):
    row, bundle, source, xml, _ = fixture(tmp_path)
    args = dict(bundle=bundle, source=source, xml=xml, expected_source_hash="bad",
                expected_xml_hash=digest(xml), index=XMLWindowIndex(xml))
    with pytest.raises(ValueError, match="checksum"):
        verify_passage(row, **args)
    with pytest.raises(ValueError, match="performance MIDI"):
        verify_passage({**row, "source_material": "performance_midi"}, **args)


def test_cli_extracts_separate_features_resumes_and_invalidates_changed_cache(tmp_path):
    row, bundle, source, xml, prepared = fixture(tmp_path)
    corpus = tmp_path / "corpus"
    upstream = corpus / "sources/asap-dataset"
    work = upstream / "Chopin/Test"
    work.mkdir(parents=True)
    source_copy = corpus / "source.mid"
    source_copy.write_bytes(source.read_bytes())
    xml_copy = work / "xml_score.musicxml"
    xml_copy.write_bytes(xml.read_bytes())
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"revision": "test", "files": [
        {"path": "Chopin/Test/midi_score.mid", "sha256": digest(source_copy)},
        {"path": "Chopin/Test/xml_score.musicxml", "sha256": digest(xml_copy)}]}))
    row.update(composer="Frédéric Chopin", work_id="w", embedding_row="0", source_path="source.mid")
    with (bundle / "passages.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (bundle / "metadata.json").write_text(json.dumps({"table_file": "passages.csv", "run_id": "test"}))
    output = tmp_path / "audit"
    script = Path(__file__).resolve().parents[1] / "scripts/audit_score_correspondence.py"
    command = [sys.executable, str(script), "--bundle", str(bundle), "--corpus-root", str(corpus),
               "--pin-manifest", str(pins), "--output-dir", str(output), "--extract-features"]
    for _ in range(2):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert json.loads((output / "summary.json").read_text())["statuses"] == {"verified": 1}
        features = list(csv.DictReader((output / "verified_features.csv").open()))
        assert len(features) == 1
        assert features[0]["passage_id"] == "p"
        assert features[0]["pitched_note_count"] == "1"
    assert digest(source_copy) == digest(source)
    assert digest(xml_copy) == digest(xml)
    prepared.write_bytes(prepared.read_bytes() + b"\n")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "summary.json").read_text())["statuses"] == {"unverified": 1}
    assert not list(csv.DictReader((output / "verified_features.csv").open()))


def test_cli_preflight_does_not_write_when_corpus_missing(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/audit_score_correspondence.py"
    output = tmp_path / "audit"
    result = subprocess.run([sys.executable, str(script), "--bundle", str(tmp_path),
        "--corpus-root", str(tmp_path / "missing"), "--output-dir", str(output)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "missing or unreadable" in result.stderr
    assert not output.exists()
