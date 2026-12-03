#!/usr/bin/env python3
"""Resume Bach XML preparation, embeddings and three-composer analysis by phase."""
from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from piano_clamp.bach_workflow import BachWorkflow
from piano_clamp.corpus_coverage import expand_path
from piano_clamp.data_loading import load_pipeline_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, help="Isolated run directory; reuse the same path to resume")
    parser.add_argument("--phase", choices=("prepare", "embed", "analyze", "all", "status"), default="prepare",
                        help="Default CPU preparation. Every phase resumes prerequisite checkpoints.")
    parser.add_argument("--config", default=str(ROOT / "configs/embedding_config_bach_symbolic.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "reports/hpc/xml_expansion_audit/input/current_bach_manifest.csv"))
    parser.add_argument("--corpus-root", help="Explicit override; otherwise use selected machine/run config")
    parser.add_argument("--reference-bundle", help="Clean Chopin/Mozart XML passage bundle")
    parser.add_argument("--reference-features", help="Passage feature CSV, not work-level averages")
    parser.add_argument("--prompt-bundle", help="Compatible existing C2 text bundle")
    parser.add_argument("--analysis-summary", default=str(ROOT / "reports/hpc/xml_expansion_analysis/reports/feature_embedding_correlation_summary.json"),
                        help="Supplies existing reference paths when not explicitly overridden")
    parser.add_argument("--inventory", default=str(ROOT / "reports/hpc/artifact_inventory/latest.json"))
    parser.add_argument("--inventory-output", default=str(ROOT / "reports/hpc/artifact_inventory"))
    parser.add_argument("--reuse-bundle", action="append", default=[], help="Repeat for explicit reuse candidates; otherwise inspect inventory")
    parser.add_argument("--chunk-size", type=int, default=25, help="Unique pending contents per checkpointed inference chunk")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Only used if inference is needed")
    parser.add_argument("--limit-works", type=int, help="Small pilot selection; keep its own output root")
    args = parser.parse_args(argv)
    try:
        output = expand_path(args.output_root)
        if args.phase == "status":
            progress = output / "progress.json"
            if not progress.is_file():
                raise ValueError(f"no saved progress at {progress}")
            print(progress.read_text())
            return 0
        summary = json.loads(expand_path(args.analysis_summary).read_text())
        config = load_pipeline_config(expand_path(args.config), manifest=expand_path(args.manifest), device=args.device)
        if args.corpus_root:
            config["corpus_root"] = str(expand_path(args.corpus_root, directory=True))
        workflow = BachWorkflow(root=output, config=config, manifest=expand_path(args.manifest),
            reference=args.reference_bundle or summary["passage_bundle"],
            reference_features=args.reference_features or summary["feature_table"],
            prompts=args.prompt_bundle or summary["prompt_bundle"], inventory=expand_path(args.inventory),
            inventory_output=expand_path(args.inventory_output), reuse=args.reuse_bundle,
            phase=args.phase, device=args.device, chunk_size=args.chunk_size, limit_works=args.limit_works)
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            return workflow.run()
        finally:
            signal.signal(signal.SIGTERM, previous)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Preflight: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
