import json
from pathlib import Path

import pytest

from piano_clamp.corpus_coverage import build_coverage, expand_path


def row(wid, title, **kw):
    return {"work_id": wid, "composer": "Wolfgang Amadeus Mozart", "work_title": title, **kw}


def test_dedup_preserves_editions_and_separates_movements():
    rows = [row("a", "Sonata K.330: I. Allegro"),
            row("b", "Sonata KV 330: 1. Allegro - Live"),
            row("c", "Sonata K.330: II. Andante")]
    versions = [{"work_id": w, "score_version_id": w, "edition_label": w,
                 "source_file_path": f"{w}.musicxml"} for w in ("a", "b")]
    coverage, aliases = build_coverage(rows, versions,
        [("bundle.csv", [{"work_id": "b", "passage_id": "p", "embedding_row": "0"},
                          {"work_id": "c", "embedding_row": ""}])],
        [("aggregate.csv", [{"work_id": "a", "source_passage_count": "100"}])])
    assert len(coverage) == 2
    first = next(r for r in coverage if r["movement"] == "1")
    assert first["work_ids"] == "a;b"
    assert len(json.loads(first["score_editions"])) == 2
    assert first["embedding_status"] == "observed"
    assert json.loads(first["feature_evidence"])[0]["unit"] == "work_or_mixed"
    assert all(a["coverage_id"] == first["coverage_id"] for a in aliases if a["work_id"] in ("a", "b"))
    assert next(r for r in coverage if r["movement"] == "2")["embedding_status"].startswith("unknown")


def test_missing_movement_conflict_and_unknown_assets_not_silently_merged():
    rows = [row("a", "Sonata K.330"), row("b", "Sonata K.330: I. Allegro"),
            row("c", "Sonata K.330: I. Allegro", score_path="K.576/1/score.mxl")]
    coverage, _ = build_coverage(rows, [], [], [])
    assert len(coverage) == 3
    assert {r["identity_status"] for r in coverage} == {"unresolved_identity", "catalogue_movement", "conflicting_identity"}
    assert all(a["state"] == "not_checked" for r in coverage for a in json.loads(r["assets"]))


def test_missing_environment_and_missing_root_fail_preflight(monkeypatch, tmp_path):
    monkeypatch.delenv("PIANO_CLAMP_CORPUS_ROOT", raising=False)
    with pytest.raises(ValueError, match="export PIANO_CLAMP_CORPUS_ROOT"):
        expand_path("${PIANO_CLAMP_CORPUS_ROOT}", directory=True)
    with pytest.raises(ValueError, match="missing or unreadable"):
        expand_path(str(tmp_path / "absent"), directory=True)


def test_readability_is_explicit(tmp_path):
    (tmp_path / "score.xml").write_text("score")
    coverage, _ = build_coverage([row("a", "Minuet K.4", score_path="score.xml")], [], [], [], corpus_root=tmp_path)
    assert json.loads(coverage[0]["assets"])[0]["state"] == "readable"


def test_underscore_catalogue_paths_and_quarantined_hashes_stay_separate():
    rows = [row("a", "Sonata K.570: III. Allegro", score_path="Piano_Sonata_K.576/3._Allegro/score.mxl"),
            row("b", "Sonata K.570: III. Allegro", audit_decision="quarantined")]
    coverage, _ = build_coverage(rows, [], [], [])
    assert len(coverage) == 2
    assert all(r["identity_status"] == "conflicting_identity" for r in coverage)


def test_verified_feature_sidecars_count_but_failed_features_do_not():
    coverage, _ = build_coverage([row("a", "Minuet K.4"), row("b", "Minuet K.2")], [], [],
        [("sidecars.csv", [{"work_id": "a", "status": "verified", "passage_id": "p"},
                           {"work_id": "b", "status": "failed", "passage_id": "q"}])])
    assert next(r for r in coverage if r["work_ids"] == "a")["feature_status"] == "observed"
    assert next(r for r in coverage if r["work_ids"] == "b")["feature_status"].startswith("unknown")
