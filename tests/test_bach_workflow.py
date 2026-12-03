import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from piano_clamp.bach_workflow import (
    BACH, BachWorkflow, atomic_csv, atomic_json, checked_bundle, workflow_lock,
)
from piano_clamp.embedding_io import sha256_path, write_embedding_bundle
from piano_clamp.features import extract_musicxml_features
from piano_clamp.prepare import crop_musicxml


def score_xml(measures=20, base=0):
    notes = []
    for i in range(measures):
        step = ("C", "D", "E", "F", "G", "A", "B")[(i + base) % 7]
        notes.append(f'''<measure number="{i + 1}">
          <attributes><divisions>1</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>{step}</step><octave>4</octave></pitch>
          <duration>4</duration><type>whole</type></note></measure>''')
    return ('''<score-partwise version="3.1"><part-list><score-part id="P1">
        <part-name>Piano</part-name></score-part></part-list><part id="P1">'''
        + "".join(notes) + "</part></score-partwise>").encode()


def write_bundle(path, rows, *, prompt=False, meta=None):
    matrix = np.zeros((len(rows), 768), dtype=np.float32)
    for i in range(len(rows)):
        matrix[i, 2 + i % 766] = 1
    matrix[:, 0] = 0.1
    matrix[:, 1] = 0.2
    rows = [{**r, "embedding_row": i} for i, r in enumerate(rows)]
    metadata = {"model_space": "c2", "checkpoint_hash": "checkpoint",
                "CLaMP_repository_commit": "vendor", "stage": "text" if prompt else "passages_symbolic",
                "source_material": "text" if prompt else "score", **(meta or {})}
    write_embedding_bundle(path, matrix, rows, matrix_filename="vectors.npy", table_filename="rows.csv",
        fields=list(dict.fromkeys(k for row in rows for k in row)), id_field="prompt_id" if prompt else "passage_id",
        metadata=metadata)


def setup(tmp_path, **changes):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "bach.xml").write_bytes(score_xml())
    manifest = tmp_path / "manifest.csv"
    atomic_csv(manifest, [{"passage_id": "bach", "composer": BACH, "work_id": "bach-work",
        "composition_id": "bach-composition", "movement_id": "prelude", "score_path": "bach.xml",
        "bar_start": 1, "bar_end": 20}])
    reference = tmp_path / "reference"
    rows, features = [], []
    for composer, slug in (("Frédéric Chopin", "chopin"), ("Wolfgang Amadeus Mozart", "mozart")):
        source = corpus / f"{slug}.xml"
        source.write_bytes(score_xml(base=1 if slug == "chopin" else 2))
        for width in (4, 8, 16):
            pid = f"{slug}-{width}"
            cropped = tmp_path / f"{pid}.xml"
            cropped.write_bytes(crop_musicxml(source.read_bytes(), start_index=0, window_bars=width)[0])
            row = {"passage_id": pid, "work_id": f"{slug}-work", "composer": composer,
                "bar_start": 1, "bar_end": width, "content_hash": sha256_path(cropped),
                "score_path": source.name, "passage_generation_method": f"fixed_{width}_bars_stride_{width // 2}"}
            rows.append(row)
            features.append({**row, **extract_musicxml_features(cropped)})
    write_bundle(reference, rows)
    reference_features = tmp_path / "reference_features.csv"
    atomic_csv(reference_features, features)
    prompts = tmp_path / "prompts"
    write_bundle(prompts, [{"prompt_id": "p1", "prompt_text": "tonal music"},
                           {"prompt_id": "p2", "prompt_text": "chromatic music"}], prompt=True)
    inventory = tmp_path / "inventory.json"
    atomic_json(inventory, {"artifacts": [], "embedding_roots": [str(tmp_path / "old_embeddings")],
                            "store_roots": [str(tmp_path / "store")]})
    options = dict(root=tmp_path / "output", corpus_root=corpus, manifest=manifest, reference=reference,
        reference_features=reference_features, prompts=prompts, inventory=inventory,
        inventory_output=tmp_path / "inventory_output", chunk_size=3, phase="prepare", device="cpu")
    options.update(changes)
    corpus_root = options.pop("corpus_root")
    config = {"corpus_root": str(corpus_root), "checkpoint_sha256": "checkpoint",
              "checkpoint_path": str(tmp_path / "weights"), "vendor_root": str(tmp_path / "vendor")}
    options["config"] = config
    return options


def execute(options):
    workflow = BachWorkflow(**options)
    with patch.object(workflow, "refresh_inventory") as refresh:
        code = workflow.run()
    assert refresh.call_count == 1
    return workflow, code


def test_cpu_preparation_resumes_without_reextracting_and_repairs_tampering(tmp_path):
    options = setup(tmp_path)
    workflow, code = execute(options)
    assert code == 0
    assert workflow.state["status"] == "ready_for_embedding"
    assert len(workflow.passages) == 14
    assert workflow.state["stages"]["reuse"]["pending_embeddings"] > 0
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", side_effect=AssertionError("should resume")):
        resumed, code = execute(options)
    assert code == 0
    assert len(resumed.feature_rows) == 14
    prepared = Path(resumed.passages[0]["prepared_path"])
    expected = resumed.passages[0]["content_hash"]
    prepared.write_bytes(b"damaged")
    repaired, code = execute(options)
    assert code == 0
    assert sha256_path(prepared) == expected


def test_bad_score_is_reported_and_valid_scores_continue(tmp_path):
    options = setup(tmp_path)
    rows = list(csv.DictReader(options["manifest"].open()))
    rows.append({**rows[0], "work_id": "bad-work", "passage_id": "bad", "score_path": "missing.xml"})
    atomic_csv(options["manifest"], rows)
    workflow, code = execute(options)
    assert code == 0
    assert len(workflow.passages) == 14
    assert any(f["item"] == "bad-work" for f in workflow.failures)


def test_feature_failure_retries_only_failed_item(tmp_path):
    options = setup(tmp_path)
    original = extract_musicxml_features
    calls = []
    def fail_once(path):
        calls.append(path)
        if len(calls) == 1:
            raise ValueError("single bad passage")
        return original(path)
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", side_effect=fail_once):
        workflow, code = execute(options)
    assert code == 0
    assert len(workflow.feature_rows) == 13
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", wraps=original) as extract:
        workflow, code = execute(options)
    assert code == 0
    assert extract.call_count == 1
    assert len(workflow.feature_rows) == 14


def test_global_preflight_rejects_missing_reference_without_outputs(tmp_path):
    options = setup(tmp_path)
    options["reference_features"] = tmp_path / "missing.csv"
    with pytest.raises(ValueError, match="missing or unreadable"):
        BachWorkflow(**options)
    assert not options["root"].exists()


def test_incompatible_model_and_concurrent_writer_are_rejected(tmp_path):
    options = setup(tmp_path)
    options["config"]["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError, match="checkpoint_hash"):
        BachWorkflow(**options)
    with workflow_lock(options["root"]):
        with pytest.raises(ValueError, match="another workflow"):
            with workflow_lock(options["root"]):
                pass


def test_partial_embedding_run_keeps_vectors_then_resumes_and_analyzes(tmp_path):
    options = setup(tmp_path)
    prepared, _ = execute(options)
    keys = list(dict.fromkeys(r["content_hash"] for r in prepared.passages))
    calls = []
    class Backend:
        def __init__(self, *args, **kwargs):
            pass
        def embed_symbolic(self, sources, **kwargs):
            calls.append(set(sources))
            if len(calls) == 2:
                raise RuntimeError("interrupted model process")
            vectors = {}
            for index, h in enumerate(sources):
                vector = np.zeros(768, dtype=np.float32)
                vector[20 + keys.index(h)] = 1
                vector[0] = 0.1
                vectors[h] = vector
            return vectors, {}
    options["phase"] = "embed"
    with patch("piano_clamp.bach_workflow.git_commit", return_value="vendor"), \
         patch("piano_clamp.bach_workflow.sha256_path", wraps=sha256_path) as hashed, \
         patch("piano_clamp.clamp_backend.ClampBackend", Backend):
        # A real temporary checkpoint proves the configured checkpoint check.
        checkpoint = Path(options["config"]["checkpoint_path"])
        checkpoint.write_bytes(b"weights")
        def actual_hash(path):
            return "checkpoint" if Path(path) == checkpoint else sha256_path(path)
        hashed.side_effect = actual_hash
        failed, code = execute(options)
        assert code == 1
        assert failed.state["status"] == "needs_attention"
        cached = {h for h in keys if failed.vector_valid(h)}
        assert len(cached) == 3
        calls.clear()
        # Now return vectors for all remaining chunks.
        def succeed(sources, **kwargs):
            assert not cached.intersection(sources)
            vectors = {h: np.eye(1, 768, 20 + keys.index(h), dtype=np.float32)[0] for h in sources}
            for v in vectors.values():
                v[0] = 0.1
            return vectors, {}
        with patch.object(Backend, "embed_symbolic", side_effect=succeed):
            finished, code = execute(options)
        assert code == 0
        assert finished.state["status"] == "ready_for_analysis"
    options["phase"] = "analyze"
    analyzed, code = execute(options)
    assert code == 0
    summary = json.loads((options["root"] / "analysis/reports/feature_embedding_correlation_summary.json").read_text())
    assert summary["aligned_unit_count"] == 3
    assert set(analyzed.state["stages"]["combine"]["coverage"]) == {BACH, "Frédéric Chopin", "Wolfgang Amadeus Mozart"}
    # Completed analysis is reused too, not merely the expensive embedding stage.
    with patch("piano_clamp.bach_workflow.subprocess.run", side_effect=AssertionError("analysis should resume")):
        _, code = execute(options)
    assert code == 0


def test_changed_source_invalidates_passages_and_features(tmp_path):
    options = setup(tmp_path)
    workflow, _ = execute(options)
    row = workflow.validated[0]
    (workflow.corpus / row["score_path"]).write_bytes(score_xml(base=3))
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", wraps=extract_musicxml_features) as extract:
        changed, code = execute(options)
    assert code == 0
    assert extract.call_count == len(changed.passages)


def test_reuse_checks_compatibility_and_copies_only_needed_content(tmp_path):
    options = setup(tmp_path)
    prepared, _ = execute(options)
    reuse = tmp_path / "reuse"
    wanted = prepared.passages[0]["content_hash"]
    write_bundle(reuse, [{"passage_id": "old-id", "content_hash": wanted},
                         {"passage_id": "other", "content_hash": "a" * 64}])
    options["reuse"] = [reuse]
    resumed, code = execute(options)
    assert code == 0
    assert resumed.vector_valid(wanted)
    assert not resumed.vector_path("a" * 64).exists()
    assert resumed.state["stages"]["reuse"]["newly_reused"] == 1
    assert resumed.state["stages"]["reuse"]["pending_embeddings"] == 13


def test_keyboard_interrupt_keeps_item_checkpoints_and_refreshes_inventory(tmp_path):
    options = setup(tmp_path)
    calls = []
    def interrupted(path):
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return extract_musicxml_features(path)
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", side_effect=interrupted):
        workflow, code = execute(options)
    assert code == 130
    assert workflow.state["status"] == "interrupted"
    assert workflow.state["stages"]["features"]["status"] == "interrupted"
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", wraps=extract_musicxml_features) as extract:
        resumed, code = execute(options)
    assert code == 0
    assert extract.call_count == 12


def test_corrupt_vector_and_checkpoint_are_not_silently_reused(tmp_path):
    options = setup(tmp_path)
    workflow, _ = execute(options)
    h = workflow.passages[0]["content_hash"]
    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 1
    workflow.save_vector(h, vector)
    assert workflow.vector_valid(h)
    vector = np.roll(vector, 1)
    np.save(workflow.vector_path(h), vector)
    assert not workflow.vector_valid(h)
    checkpoint = next((options["root"] / "checkpoints/features").glob("*.json"))
    checkpoint.write_text("broken JSON")
    with patch("piano_clamp.bach_workflow.extract_musicxml_features", wraps=extract_musicxml_features) as extract:
        _, code = execute(options)
    assert code == 0
    assert extract.call_count == 1


def test_run_directory_cannot_be_reused_with_changed_scope(tmp_path):
    options = setup(tmp_path)
    execute(options)
    options["limit_works"] = 1
    with pytest.raises(ValueError, match="different inputs"):
        execute(options)


def test_aggregate_features_are_rejected_in_preflight(tmp_path):
    options = setup(tmp_path)
    rows = list(csv.DictReader(options["reference_features"].open()))
    atomic_csv(options["reference_features"], [{**row, "source_passage_count": "100"} for row in rows])
    with pytest.raises(ValueError, match="work-level averages"):
        BachWorkflow(**options)


def test_inventory_refresh_preserves_roots_and_discovers_new_bundle(tmp_path):
    options = setup(tmp_path)
    workflow, _ = execute(options)
    row = {**workflow.passages[0], "embedding_row": 0}
    workflow.publish(options["root"] / "embeddings/passages", np.eye(1, 768, dtype=np.float32), [row], "test")
    workflow.refresh_inventory()
    inventory = json.loads((options["inventory_output"] / "latest.json").read_text())
    assert str(tmp_path / "old_embeddings") in inventory["embedding_roots"]
    assert str(options["root"] / "embeddings") in inventory["embedding_roots"]
    assert str(tmp_path / "store") in inventory["store_roots"]
    assert any(r["row_count"] == "1" and r["path"] == str(options["root"] / "embeddings/passages")
               for r in inventory["artifacts"])


def test_inventory_refresh_failure_is_visible_without_losing_cpu_progress(tmp_path):
    options = setup(tmp_path)
    workflow = BachWorkflow(**options)
    with patch.object(workflow, "refresh_inventory", side_effect=RuntimeError("inventory unavailable")):
        assert workflow.run() == 1
    assert "refresh_failed" in workflow.state["inventory"]
    assert (options["root"] / "bach_features.csv").is_file()
