#!/usr/bin/env python3
"""Build lightweight work coverage; no model loading or embedding writes."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from piano_clamp.corpus_coverage import build_coverage, digest, expand_path, read_csv, write_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", default=str(ROOT / "reports/hpc/xml_expansion_audit"))
    parser.add_argument("--manifest", action="append", default=[], help="Additional selected manifests")
    parser.add_argument("--embedding-table", action="append", default=[], help="Per-row bundle table with work_id and embedding_row")
    parser.add_argument("--embedding-projection-table", action="append", default=[], help="Derived work-level PCA table; recorded separately from direct bundle evidence")
    parser.add_argument("--feature-table", action="append", default=[], help="Feature table with work_id; aggregate tables remain labeled as aggregate")
    parser.add_argument("--corpus-root", help="Optional live file checks; omitted means metadata-only")
    parser.add_argument("--inventory", default=str(ROOT / "reports/hpc/artifact_inventory/embeddings_inventory.csv"), help="Bundle-level inventory, retained separately from per-work evidence")
    parser.add_argument("--alignment-audit", default=str(ROOT / "reports/research/asap_musicxml_audit/upstream_audit.json"))
    parser.add_argument("--alignment-pilot", help="Optional upstream correspondence pilot JSON; never counted as verified HPC coverage")
    parser.add_argument("--output-dir", default=str(ROOT / "reports/research/corpus_coverage"))
    args = parser.parse_args(argv)
    audit = expand_path(args.audit_root, directory=True)
    corpus = expand_path(args.corpus_root, directory=True) if args.corpus_root else None
    inputs = {}
    for source in (Path(__file__), ROOT / "src/piano_clamp/corpus_coverage.py",
                   ROOT / "src/piano_clamp/xml_expansion.py"):
        inputs[str(source.resolve())] = digest(source)

    def load(path):
        path = expand_path(str(path))
        rows = read_csv(path)
        inputs[str(path)] = digest(path)
        return rows

    manifests = [audit / "input/current_main_manifest.csv", audit / "input/current_bach_manifest.csv",
                 audit / "review/expanded_manifest.csv", *args.manifest]
    observations = []
    for manifest in manifests:
        rows = load(manifest)
        for row in rows:
            if not row.get("work_id") or not row.get("composer"):
                raise ValueError(f"manifest requires nonempty work_id and composer: {manifest}")
            row["selection_source"] = str(manifest)
        observations.extend(rows)
    # Include audited XML candidates, without claiming they were selected or validated.
    decisions = {r["sha256"]: r["decision"] for r in load(audit / "review/decision.csv")}
    for row in load(audit / "input/usable_xml_scores.csv"):
        observations.append({**row, "score_path": row["xml_path"], "selection_source": "audited_xml_candidate",
                             "audit_decision": decisions.get(row.get("sha256", ""), "unknown")})
    scores = load(audit / "input/score_versions.csv")
    embeddings = [(str(p), load(p)) for p in args.embedding_table]
    features = [(str(p), load(p)) for p in args.feature_table]
    inventory = load(args.inventory)
    audit_path = expand_path(args.alignment_audit)
    alignment_audit = json.loads(audit_path.read_text())
    inputs[str(audit_path)] = digest(audit_path)
    pilot = {}
    if args.alignment_pilot:
        pilot_path = expand_path(args.alignment_pilot)
        pilot = json.loads(pilot_path.read_text())
        inputs[str(pilot_path)] = digest(pilot_path)
    for path, rows in embeddings:
        if rows and not {"work_id", "embedding_row"}.issubset(rows[0]):
            raise ValueError(f"embedding table requires work_id and embedding_row: {path}")
    for path in args.embedding_projection_table:
        rows = load(path)
        if rows and not {"work_id", "pc1"}.issubset(rows[0]):
            raise ValueError(f"projection table requires work_id and pc1: {path}")
        embeddings.append((str(path), [{**r, "_projection_evidence": "true"} for r in rows]))
    for path, rows in features:
        if rows and "work_id" not in rows[0]:
            raise ValueError(f"feature table requires work_id: {path}")
    coverage, aliases = build_coverage(observations, scores, embeddings, features, corpus_root=corpus)
    output = expand_path(args.output_dir)
    # All inputs pass preflight before the first write.
    write_csv(output / "work_coverage.csv", coverage, list(coverage[0]) if coverage else ["coverage_id"])
    write_csv(output / "work_aliases.csv", aliases, ["coverage_id", "work_id", "identity_status"])
    inventory_fields = ["artifact_id", "location", "kind", "status", "path", "run_id", "row_count",
                        "composer_scope", "updated_at", "table_file", "table_sha256"]
    write_csv(output / "bundle_inventory.csv", inventory, inventory_fields)
    normalize_title = lambda value: re.sub(r"[^a-z0-9]", "", value.casefold())
    gaps = []
    for work in alignment_audit["works"]:
        title = normalize_title(work["work"].removeprefix("Chopin/"))
        candidates = sorted({r["work_id"] for r in observations
            if normalize_title(r.get("work_title") or r.get("title", "")) == title})
        samples = [r for r in pilot.get("samples", []) if r["work"] == work["work"]]
        gaps.append({"upstream_work": work["work"], "candidate_work_ids": ";".join(candidates),
                     "identity_evidence": "normalized_title_candidates_only_not_alignment_proof",
                     "source_midi_sha256": work["midi_sha256"], "xml_sha256": work["xml_sha256"],
                     "upstream_samples": len(samples),
                     "upstream_exact_matches": sum(r["status"] == "verified" for r in samples),
                     "upstream_export_or_validation_errors": sum(r["status"] == "unverified" for r in samples),
                     "hpc_correspondence_status": "unverified_requires_live_prepared_cache",
                     "next_step": "audit_score_correspondence.py with checksum-pinned source files and embedding bundle"})
    write_csv(output / "alignment_gaps.csv", gaps, list(gaps[0]) if gaps else ["upstream_work"])
    summary = {"scope": "selected manifests plus audited XML candidates",
               "asset_verification": "live_readability" if corpus else "metadata_only",
               "work_id_count": len(aliases), "coverage_unit_count": len(coverage),
               "by_composer": dict(Counter(r["composer"] for r in coverage)),
               "identity_status": dict(Counter(r["identity_status"] for r in coverage)),
               "observed_feature_units": sum(r["feature_status"] == "observed" for r in coverage),
               "observed_embedding_units": sum(r["embedding_status"] == "observed" for r in coverage),
               "inputs_sha256": inputs,
               "notes": ["Unknown coverage is not evidence of missing artifacts.",
                         "Bundle-wide inventory counts cannot establish per-work coverage.",
                         "Aggregate features do not prove full passage-feature coverage.",
                         "Catalogues without required movement evidence remain separate work IDs."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Corpus coverage", "", "Scope: selected manifests and audited XML candidates. "
             "These counts describe conservative coverage entries, not a claim that every entry is a distinct composition.", "",
             "| Composer | Coverage entries | Unresolved/conflicting identities | Feature evidence | Embedding evidence |",
             "|---|---:|---:|---:|---:|"]
    for composer in sorted(summary["by_composer"]):
        rows = [r for r in coverage if r["composer"] == composer]
        lines.append(f"| {composer} | {len(rows)} | {sum(r['identity_status'] != 'catalogue_movement' for r in rows)} | "
                     f"{sum(r['feature_status'] == 'observed' for r in rows)} | {sum(r['embedding_status'] == 'observed' for r in rows)} |")
    lines += ["", f"Consolidated {len(aliases)} recorded work IDs into {len(coverage)} entries.", "",
              f"Asset checks: `{summary['asset_verification']}`. "
              "Unknown means unobserved in the supplied tables, not absent on the HPC.", "",
              "`work_coverage.csv` retains catalogue/movement, edition/checksum records, asset paths and evidence tables. "
              "`work_aliases.csv` maps original work IDs to coverage entries. "
              "`bundle_inventory.csv` retains bundle-level inventory separately; its totals are not assigned to works.", "",
              "`alignment_gaps.csv` tracks the nine Chopin source pairs. Candidate work IDs are title-based discovery hints, "
              "not approved correspondence links. Upstream pilot results never certify existing HPC passages.", "",
              "See `summary.json` for input checksums and evidence limitations."]
    (output / "coverage_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs_sha256"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
