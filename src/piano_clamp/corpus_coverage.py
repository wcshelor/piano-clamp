"""Conservative work coverage from explicit metadata snapshots, never inferred matrices."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from .xml_expansion import (
    derive_candidate_identity, detect_title_path_catalogue_mismatch,
    extract_k_catalogues, normalize_composer,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"missing or unreadable input table: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expand_path(value: str, *, directory: bool = False) -> Path:
    for variable in re.findall(r"\$(?:\{(\w+)\}|(\w+))", value):
        name = variable[0] or variable[1]
        if not os.environ.get(name, "").strip():
            hint = (" On the HPC: export PIANO_CLAMP_CORPUS_ROOT="
                    "/home/student/w/wshelor/share/datasets/classical-performance-corpus"
                    if name == "PIANO_CLAMP_CORPUS_ROOT" else "")
            raise ValueError(f"path references unset or empty variable {name}.{hint}")
    path = Path(os.path.expandvars(value)).expanduser().resolve()
    if directory and (not path.is_dir() or not os.access(path, os.R_OK | os.X_OK)):
        raise ValueError(f"missing or unreadable directory: {path}")
    return path


def identity(row: dict) -> tuple[str, str, str, str]:
    """Do not merge unspecified sonata movements or conflicting title/path claims."""
    composer = normalize_composer(row.get("composer", ""))
    title = row.get("work_title") or row.get("title", "")
    source = (row.get("score_path") or row.get("xml_path", "")).replace("_", " ")
    catalogue, movement, _ = derive_candidate_identity(
        {**row, "title": title, "xml_path": source}
    )
    conflict = detect_title_path_catalogue_mismatch(
        extract_k_catalogues(title), extract_k_catalogues(source)
    )
    # Title-only labels such as 'Piano Sonatas 12-1' have no reliable catalogue.
    # A missing movement is not synonymous with an entire sonata or its first movement.
    needs_movement = bool(re.search(r"sonat|concerto|clavier", title, re.I))
    if conflict or row.get("audit_decision") == "quarantined":
        state = "conflicting_catalogue"
    elif not catalogue or (needs_movement and not movement):
        state = "unresolved_identity"
    else:
        state = "catalogue_movement"
    key = (f"{composer}|{catalogue}|{movement or 'standalone'}" if state == "catalogue_movement"
           else f"{composer}|unresolved|{row['work_id']}")
    return key, catalogue or "", movement or "", state


def build_coverage(
    observations: list[dict], score_versions: list[dict],
    embedding_tables: list[tuple[str, list[dict]]],
    feature_tables: list[tuple[str, list[dict]]],
    *, corpus_root: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Keep editions, source IDs and evidence separate from musical-work deduplication."""
    by_work: dict[str, list[dict]] = defaultdict(list)
    for row in observations:
        if row.get("work_id"):
            by_work[row["work_id"]].append(row)
    groups: dict[str, list[str]] = defaultdict(list)
    claims = {}
    for wid, rows in sorted(by_work.items()):
        derived = [identity(row) for row in rows]
        valid = {d[0] for d in derived if d[3] == "catalogue_movement"}
        conflicting = any(d[3] == "conflicting_catalogue" for d in derived) or len(valid) > 1
        if conflicting:
            claim = (f"conflict|{wid}", "", "", "conflicting_identity")
        elif valid:
            claim = next(d for d in derived if d[0] in valid)
        else:
            claim = derived[0]
        claims[wid] = claim
        groups[claim[0]].append(wid)
    versions = defaultdict(list)
    for row in score_versions:
        versions[row.get("work_id", "")].append(row)

    def evidence(tables, ids, embedding):
        found = []
        for path, rows in tables:
            matching = [r for r in rows if r.get("work_id") in ids and (
                (str(r.get("embedding_row", "")).strip() != "" or r.get("_projection_evidence") == "true") if embedding
                else r.get("status", "success") in ("", "success", "ok", "verified")
            )]
            if matching:
                found.append({"table": path, "rows": len(matching),
                              "kind": "derived_projection" if all(r.get("_projection_evidence") for r in matching) else "table_rows",
                              "unit": "passage" if all(r.get("passage_id") and
                                 "source_passage_count" not in r for r in matching) else "work_or_mixed"})
        return found

    result, aliases = [], []
    for key, ids in sorted(groups.items()):
        rows = [r for wid in ids for r in by_work[wid]]
        editions = [r for wid in ids for r in versions[wid]]
        # Audited alternatives can have paths/checksums absent from the canonical
        # score-version registry. Keep those as distinct, explicitly unnamed editions.
        for r in rows:
            source = r.get("score_path") or r.get("xml_path", "")
            if source and Path(source).suffix.lower() in {".xml", ".musicxml", ".mxl", ".mid", ".midi"}:
                editions.append({"score_version_id": r.get("score_version_id", ""),
                    "edition_label": "observed_source", "source_file_path": source,
                    "notation_format": Path(source).suffix.lower().lstrip("."),
                    "source_dataset": r.get("source_dataset", ""), "sha256": r.get("sha256", "")})
        paths = {r.get(f, "") for r in rows for f in ("score_path", "mxl_path", "midi_path", "audio_path")}
        paths.update(r.get("source_file_path", "") for r in editions)
        paths.discard("")
        claim = claims[ids[0]]
        coverage_id = "cw_" + hashlib.sha256(key.encode()).hexdigest()[:16]
        em, ft = evidence(embedding_tables, ids, True), evidence(feature_tables, ids, False)
        asset_states = []
        for value in sorted(paths):
            path = Path(value)
            if corpus_root is None:
                state = "not_checked"
            else:
                path = path if path.is_absolute() else corpus_root / path
                state = "readable" if path.is_file() and os.access(path, os.R_OK) else "missing_or_unreadable"
            asset_states.append({"path": value, "state": state})
        result.append({
            "coverage_id": coverage_id, "composer": normalize_composer(rows[0].get("composer", "")),
            "catalogue": claim[1], "movement": claim[2], "identity_status": claim[3],
            "work_ids": ";".join(ids), "titles": json.dumps(sorted({r.get("work_title") or r.get("title", "") for r in rows}), ensure_ascii=False),
            "selection_sources": ";".join(sorted({r.get("selection_source", "") for r in rows} - {""})),
            "audit_decisions": ";".join(sorted({r.get("audit_decision", "") for r in rows} - {""})),
            "formats": ";".join(sorted({Path(p).suffix.lower().lstrip(".") for p in paths} - {""})),
            "score_editions": json.dumps([json.loads(item) for item in sorted({json.dumps({f: r.get(f, "") for f in (
                "score_version_id", "edition_label", "notation_format", "source_dataset", "source_file_path", "sha256")}, sort_keys=True)
                for r in editions})]),
            "assets": json.dumps(asset_states),
            "feature_status": "observed" if ft else "unknown_not_in_supplied_tables",
            "feature_evidence": json.dumps(ft),
            "embedding_status": "observed" if em else "unknown_not_in_supplied_tables",
            "embedding_evidence": json.dumps(em),
        })
        aliases.extend({"coverage_id": coverage_id, "work_id": wid, "identity_status": claims[wid][3]} for wid in ids)
    return result, aliases
