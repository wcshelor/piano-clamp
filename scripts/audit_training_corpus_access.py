#!/usr/bin/env python3
"""CPU-only preflight for training-corpus source registers.

Validates the source register, source terms/status, configured corpus/output
roots, path separation, permissions, and (optionally) source availability.
Writes a readable report and machine-readable preflight.json. Never downloads.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_corpus_common import (  # noqa: E402
    VALID_ACCESS_STATUSES,
    VALID_APPROVAL_STATUSES,
    VALID_ARTIFACT_SCOPES,
    VALID_DOWNLOAD_METHODS,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    disk_usage_free,
    download_allowed,
    human_bytes,
    load_source_register,
    path_is_inside,
    validate_source_register,
)

DEFAULT_MIN_FREE_BYTES = 10 * 1024 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-register", required=True, type=Path)
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--min-free-bytes", type=int, default=DEFAULT_MIN_FREE_BYTES)
    parser.add_argument("--check-network", action="store_true",
                        help="Perform HTTP HEAD/GET availability checks for artifact URLs.")
    parser.add_argument("--network-timeout", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-output-in-git-checkout", action="store_true",
                        help="Permit an output root inside the repository (not recommended).")
    return parser


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def check_network(url: str, timeout: int) -> dict[str, Any]:
    result: dict[str, Any] = {"url": url, "ok": False, "status": None, "error": ""}
    if not url:
        result["error"] = "no URL"
        return result
    try:
        request = Request(url, method="HEAD")
        with urlopen(request, timeout=timeout) as response:
            result["ok"] = 200 <= response.status < 400
            result["status"] = response.status
            result["content_length"] = response.headers.get("Content-Length")
            result["content_type"] = response.headers.get("Content-Type")
    except Exception as exc:
        # Some hosts do not support HEAD; retry with a ranged GET.
        try:
            request = Request(url, headers={"Range": "bytes=0-0"})
            with urlopen(request, timeout=timeout) as response:
                result["ok"] = 200 <= response.status < 400
                result["status"] = response.status
                result["content_length"] = response.headers.get("Content-Length")
                result["content_type"] = response.headers.get("Content-Type")
                result["error"] = ""
        except Exception as exc2:
            result["ok"] = False
            result["error"] = f"{type(exc2).__name__}: {exc2}"
            result["initial_error"] = f"{type(exc).__name__}: {exc}"
    return result


def validate_roots(corpus_root: Path, output_root: Path, allow_in_git: bool) -> list[str]:
    errors: list[str] = []
    corpus_root = corpus_root.resolve()
    output_root = output_root.resolve()
    if not corpus_root.exists():
        if not corpus_root.parent.exists() or not os.access(corpus_root.parent, os.R_OK | os.X_OK):
            errors.append(f"corpus root parent is missing or unreadable: {corpus_root.parent}")
    else:
        if not corpus_root.is_dir():
            errors.append(f"corpus root is not a directory: {corpus_root}")
        if not os.access(corpus_root, os.R_OK | os.X_OK):
            errors.append(f"corpus root is not readable/executable: {corpus_root}")

    if output_root.exists():
        if not output_root.is_dir():
            errors.append(f"output root is not a directory: {output_root}")
        if not os.access(output_root, os.W_OK | os.X_OK):
            errors.append(f"output root is not writable: {output_root}")
    else:
        parent = output_root.parent
        if not parent.exists() or not os.access(parent, os.W_OK | os.X_OK):
            errors.append(f"output root parent is missing or not writable: {parent}")

    if not allow_in_git and path_is_inside(output_root, ROOT):
        errors.append(
            "output root is inside the Git checkout; choose HPC dataset storage outside the repository"
        )
    if path_is_inside(output_root, corpus_root) or path_is_inside(corpus_root, output_root):
        errors.append("corpus root and output root must not overlap (resolved paths)")
    return errors


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    corpus_root = args.corpus_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    register_path = args.source_register.expanduser().resolve()

    errors: list[str] = []
    warnings: list[str] = []

    if not register_path.is_file():
        errors.append(f"source register does not exist: {register_path}")
        sources: list[dict[str, Any]] = []
    else:
        try:
            sources = load_source_register(register_path)
        except Exception as exc:
            errors.append(f"failed to load source register: {type(exc).__name__}: {exc}")
            sources = []

    if args.limit is not None:
        if args.limit < 1:
            errors.append("--limit must be positive")
        else:
            sources = sources[: args.limit]

    if register_path.is_file():
        errors.extend(validate_source_register(sources))

    root_errors = validate_roots(corpus_root, output_root, args.allow_output_in_git_checkout)
    errors.extend(root_errors)

    # Source summaries and network checks.
    source_reports: list[dict[str, Any]] = []
    network_reports: list[dict[str, Any]] = []
    total_published = 0
    approved_count = 0
    downloadable_count = 0
    for source in sources:
        allowed, reason = download_allowed(source)
        if allowed:
            downloadable_count += 1
        if str(source.get("approval_status")) == "approved":
            approved_count += 1
        size = source.get("published_size_bytes")
        if isinstance(size, int) and size > 0:
            total_published += size
        entry = {
            "source_id": source.get("source_id"),
            "canonical_name": source.get("canonical_name"),
            "access_status": source.get("access_status"),
            "artifact_scope": source.get("artifact_scope"),
            "approval_status": source.get("approval_status"),
            "requires_manual_approval": source.get("requires_manual_approval"),
            "download_method": source.get("download_method"),
            "download_allowed": allowed,
            "download_block_reason": reason if not allowed else "",
            "artifact_url": source.get("artifact_url"),
            "published_size_bytes": size,
            "published_size": human_bytes(size) if isinstance(size, int) else size,
        }
        source_reports.append(entry)
        if args.check_network and source.get("artifact_url"):
            net = check_network(str(source.get("artifact_url")), args.network_timeout)
            network_reports.append({"source_id": source.get("source_id"), **net})
            if not net["ok"]:
                warnings.append(
                    f"network check failed for {source.get('source_id')}: {net.get('error') or net.get('status')}"
                )

    free_bytes = disk_usage_free(output_root)
    estimated_required = int(total_published * 1.25) if total_published else 0
    space_ok = free_bytes >= args.min_free_bytes
    if estimated_required and free_bytes < estimated_required:
        space_ok = False
        warnings.append(
            f"estimated required space {human_bytes(estimated_required)} exceeds free space {human_bytes(free_bytes)}"
        )
    if not space_ok and free_bytes < args.min_free_bytes:
        errors.append(
            f"insufficient free space: {human_bytes(free_bytes)} free, minimum {human_bytes(args.min_free_bytes)}"
        )

    # Permissions summary.
    permissions = {
        "corpus_root_exists": corpus_root.exists(),
        "corpus_root_readable": os.access(corpus_root, os.R_OK | os.X_OK) if corpus_root.exists() else False,
        "output_root_exists": output_root.exists(),
        "output_root_writable": os.access(output_root, os.W_OK | os.X_OK) if output_root.exists() else os.access(output_root.parent, os.W_OK | os.X_OK),
        "output_root_in_git_checkout": path_is_inside(output_root, ROOT),
    }

    report = {
        "generated_at": now_iso() if False else datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "git_commit": git_head(),
        "working_directory": str(Path.cwd()),
        "source_register": str(register_path),
        "corpus_root": str(corpus_root),
        "output_root": str(output_root),
        "min_free_bytes": args.min_free_bytes,
        "check_network": args.check_network,
        "summary": {
            "source_count": len(sources),
            "approved_count": approved_count,
            "downloadable_count": downloadable_count,
            "download_blocked_count": len(sources) - downloadable_count,
            "total_published_size_bytes": total_published,
            "total_published_size": human_bytes(total_published),
            "free_bytes": free_bytes,
            "free_space": human_bytes(free_bytes),
            "space_ok": space_ok,
            "error_count": len(errors),
            "warning_count": len(warnings),
        },
        "permissions": permissions,
        "sources": source_reports,
        "network": network_reports,
        "errors": errors,
        "warnings": warnings,
        "valid_values": {
            "access_status": sorted(VALID_ACCESS_STATUSES),
            "approval_status": sorted(VALID_APPROVAL_STATUSES),
            "artifact_scope": sorted(VALID_ARTIFACT_SCOPES),
            "download_method": sorted(VALID_DOWNLOAD_METHODS),
        },
    }

    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "preflight.json", report)

    # Readable report.
    lines = [
        "# Training Corpus Access Preflight",
        "",
        f"Generated: {report['generated_at']}",
        f"Host: {report['host']}",
        f"Git commit: {report['git_commit'] or 'unknown'}",
        "",
        "## Roots",
        "",
        f"- Source register: `{register_path}`",
        f"- Corpus root: `{corpus_root}`",
        f"- Output root: `{output_root}`",
        f"- Free space: {human_bytes(free_bytes)}",
        f"- Minimum required free space: {human_bytes(args.min_free_bytes)}",
        "",
        "## Summary",
        "",
        f"- Sources: {len(sources)}",
        f"- Approved: {approved_count}",
        f"- Downloadable now: {downloadable_count}",
        f"- Blocked: {len(sources) - downloadable_count}",
        f"- Published size total: {human_bytes(total_published)}",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        "",
        "## Source Status",
        "",
        "| Source | Access | Scope | Approval | Method | Downloadable | Published size |",
        "|---|---|---|---|---|---|---:|",
    ]
    for entry in source_reports:
        lines.append(
            "| {sid} | {access} | {scope} | {approval} | {method} | {dl} | {size} |".format(
                sid=entry["source_id"],
                access=entry["access_status"],
                scope=entry["artifact_scope"],
                approval=entry["approval_status"],
                method=entry["download_method"],
                dl="yes" if entry["download_allowed"] else "no",
                size=entry["published_size"],
            )
        )
    lines.extend(["", "## Errors", ""])
    if errors:
        for error in errors:
            lines.append(f"- {error}")
    else:
        lines.append("- none")
    lines.extend(["", "## Warnings", ""])
    if warnings:
        for warning in warnings:
            lines.append(f"- {warning}")
    else:
        lines.append("- none")
    lines.extend(["", "## Blocked Downloads", ""])
    for entry in source_reports:
        if not entry["download_allowed"]:
            lines.append(f"- `{entry['source_id']}`: {entry['download_block_reason']}")
    if not any(not e["download_allowed"] for e in source_reports):
        lines.append("- none")
    lines.append("")
    atomic_write_text(output_root / "access_report.md", "\n".join(lines))

    append_jsonl(
        output_root / "access_preflight_attempts.jsonl",
        {
            "timestamp": report["generated_at"],
            "stage": "preflight",
            "source_count": len(sources),
            "error_count": len(errors),
            "warning_count": len(warnings),
            "downloadable_count": downloadable_count,
        },
    )

    print(f"preflight_json={output_root / 'preflight.json'}")
    print(f"access_report={output_root / 'access_report.md'}")
    print(f"sources={len(sources)} downloadable={downloadable_count} errors={len(errors)} warnings={len(warnings)}")

    if errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
