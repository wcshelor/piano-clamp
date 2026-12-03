#!/usr/bin/env python3
"""Inventory downloaded corpus files and archive members without modifying archives.

Emits deterministic CSV/JSON manifests with stable IDs, relative paths, sizes,
checksums, extensions, archive/member provenance, and status. Reports corrupt
archives, unsupported formats, and per-item failures while continuing where safe.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_corpus_common import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    ensure_under,
    path_is_inside,
    resolve_path,
    sha256_file,
    stable_id,
)

ARCHIVE_SUFFIXES = {".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz"}

SUPPORTED_EXTENSIONS = {
    "",  # handled explicitly: no extension is unsupported
}
# Explicit supported-extension policy for corpus artifacts. Extensions not listed
# here are reported as unsupported rather than silently accepted.
SUPPORTED_FILE_EXTENSIONS = {
    ".mid", ".midi", ".abc", ".xml", ".musicxml", ".mxl", ".ly", ".mei",
    ".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml",
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz",
}

def is_supported_extension(ext: str) -> bool:
    return ext.lower() in SUPPORTED_FILE_EXTENSIONS
CSV_FIELDS = [
    "item_id",
    "item_type",
    "relative_path",
    "absolute_path",
    "size_bytes",
    "sha256",
    "extension",
    "archive_path",
    "member_path",
    "status",
    "error",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", "--root", "--input-root", dest="corpus_root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--hash-members", action="store_true", default=True)
    parser.add_argument("--no-hash-members", dest="hash_members", action="store_false")
    parser.add_argument("--max-file-size", type=int, default=None,
                        help="Skip hashing files larger than this many bytes (inventory row still recorded).")
    parser.add_argument("--allow-output-in-git-checkout", action="store_true")
    return parser


def is_archive(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_stream(handle, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = handle.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def inventory_zip(path: Path, root: Path, hash_members: bool, max_file_size: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rel = path.relative_to(root).as_posix()
    archive_id = stable_id("archive", rel)
    archive_size = path.stat().st_size
    archive_sha = sha256_file(path)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                rows.append(make_row(archive_id, "archive", path, root, archive_size, archive_sha, ".zip", "", "", "corrupt", f"corrupt member: {bad}"))
                return rows
            rows.append(make_row(archive_id, "archive", path, root, archive_size, archive_sha, ".zip", "", "", "ok", ""))
            for info in zf.infolist():
                if info.is_dir():
                    continue
                member_name = info.filename
                member_ext = Path(member_name).suffix.lower()
                member_id = stable_id("member", rel, member_name)
                size = info.file_size
                sha = ""
                status = "ok"
                error = ""
                if member_name.startswith("/") or ".." in Path(member_name).parts:
                    status = "failed"
                    error = "unsafe archive member path"
                elif hash_members and status == "ok":
                    try:
                        if max_file_size is not None and size > max_file_size:
                            status = "skipped"
                            error = f"member larger than --max-file-size ({size} bytes)"
                        else:
                            with zf.open(info, "r") as handle:
                                sha = sha256_stream(handle)
                    except Exception as exc:
                        status = "failed"
                        error = f"{type(exc).__name__}: {exc}"
                if status == "ok" and not is_supported_extension(member_ext):
                    status = "unsupported"
                    error = "unsupported file extension"
                rows.append(make_row(member_id, "archive_member", path, root, size, sha, member_ext, rel, member_name, status, error))
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        rows.append(make_row(archive_id, "archive", path, root, archive_size, archive_sha, path.suffix.lower(), "", "", "corrupt", f"{type(exc).__name__}: {exc}"))
    return rows


def inventory_tar(path: Path, root: Path, hash_members: bool, max_file_size: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rel = path.relative_to(root).as_posix()
    archive_size = path.stat().st_size
    archive_sha = sha256_file(path)
    suffix = path.suffix.lower()
    if path.name.lower().endswith((".tgz", ".tar.gz")):
        suffix = ".tar.gz"
    archive_id = stable_id("archive", rel)
    try:
        mode = "r:*"
        with tarfile.open(path, mode) as tf:
            members = tf.getmembers()
            rows.append(make_row(archive_id, "archive", path, root, archive_size, archive_sha, suffix, "", "", "ok", ""))
            for member in members:
                if not member.isfile():
                    continue
                member_name = member.name
                member_ext = Path(member_name).suffix.lower()
                member_id = stable_id("member", rel, member_name)
                size = member.size
                sha = ""
                status = "ok"
                error = ""
                if member_name.startswith("/") or ".." in Path(member_name).parts:
                    status = "failed"
                    error = "unsafe archive member path"
                elif hash_members and status == "ok":
                    try:
                        if max_file_size is not None and size > max_file_size:
                            status = "skipped"
                            error = f"member larger than --max-file-size ({size} bytes)"
                        else:
                            extracted = tf.extractfile(member)
                            if extracted is None:
                                status = "failed"
                                error = "tar member could not be extracted"
                            else:
                                sha = sha256_stream(extracted)
                    except Exception as exc:
                        status = "failed"
                        error = f"{type(exc).__name__}: {exc}"
                if status == "ok" and not is_supported_extension(member_ext):
                    status = "unsupported"
                    error = "unsupported file extension"
                rows.append(make_row(member_id, "archive_member", path, root, size, sha, member_ext, rel, member_name, status, error))
    except (tarfile.TarError, OSError, RuntimeError, EOFError) as exc:
        rows.append(make_row(archive_id, "archive", path, root, archive_size, archive_sha, suffix, "", "", "corrupt", f"{type(exc).__name__}: {exc}"))
    return rows


def make_row(item_id: str, item_type: str, path: Path, root: Path, size: int, sha: str,
             extension: str, archive_path: str, member_path: str, status: str, error: str) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "item_type": item_type,
        "relative_path": path.relative_to(root).as_posix() if item_type == "archive" else (
            f"{archive_path}::{member_path}" if item_type == "archive_member" else path.relative_to(root).as_posix()
        ),
        "absolute_path": str(path) if item_type == "archive" else (str(path) if item_type != "archive_member" else str(path)),
        "size_bytes": size,
        "sha256": sha,
        "extension": extension,
        "archive_path": archive_path,
        "member_path": member_path,
        "status": status,
        "error": error,
    }


def inventory_file(path: Path, root: Path, max_file_size: int | None) -> dict[str, Any]:
    rel = path.relative_to(root).as_posix()
    item_id = stable_id("file", rel)
    size = path.stat().st_size
    sha = ""
    status = "ok"
    error = ""
    ext = path.suffix.lower()
    if max_file_size is not None and size > max_file_size:
        status = "skipped"
        error = f"file larger than --max-file-size ({size} bytes)"
    else:
        try:
            sha = sha256_file(path)
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
    # Unsupported format detection based on explicit supported-extension policy.
    if status == "ok" and not is_supported_extension(ext):
        status = "unsupported"
        if not error:
            error = "unsupported file extension" if ext else "file has no extension"
    return {
        "item_id": item_id,
        "item_type": "file",
        "relative_path": rel,
        "absolute_path": str(path),
        "size_bytes": size,
        "sha256": sha,
        "extension": ext,
        "archive_path": "",
        "member_path": "",
        "status": status,
        "error": error,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = resolve_path(args.corpus_root)
    output_root = resolve_path(args.output_root)

    if not root.exists() or not root.is_dir():
        print(f"error: corpus root does not exist or is not a directory: {root}", file=sys.stderr)
        return 2
    if not args.allow_output_in_git_checkout:
        git_root = ROOT
        if output_root == git_root or git_root in output_root.parents:
            print("error: output root is inside the Git checkout", file=sys.stderr)
            return 2
    if path_is_inside(output_root, root) or path_is_inside(root, output_root):
        print("error: corpus root and output root must not overlap", file=sys.stderr)
        return 2
    output_root.mkdir(parents=True, exist_ok=True)

    # Collect candidate files, rejecting symlink escapes.
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            candidate = Path(dirpath) / filename
            if candidate.is_symlink():
                resolved = candidate.resolve()
                if not path_is_inside(resolved, root):
                    print(f"error: symlink escapes corpus root: {candidate} -> {resolved}", file=sys.stderr)
                    return 2
            resolved_candidate = candidate.resolve()
            if not path_is_inside(resolved_candidate, root):
                print(f"error: path escapes corpus root: {candidate}", file=sys.stderr)
                return 2
            files.append(candidate)
    files.sort(key=lambda p: p.relative_to(root).as_posix())

    if args.limit is not None:
        if args.limit < 1:
            print("error: --limit must be positive", file=sys.stderr)
            return 2
        files = files[: args.limit]

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for path in files:
        if is_archive(path):
            if path.suffix.lower() == ".zip":
                archive_rows = inventory_zip(path, root, args.hash_members, args.max_file_size)
            else:
                archive_rows = inventory_tar(path, root, args.hash_members, args.max_file_size)
            rows.extend(archive_rows)
            for r in archive_rows:
                if r["status"] in {"corrupt", "failed", "unsupported"}:
                    failures.append(r)
        else:
            row = inventory_file(path, root, args.max_file_size)
            rows.append(row)
            if row["status"] in {"failed", "unsupported"}:
                failures.append(row)

    # Deterministic ordering: relative_path, item_type, member_path.
    rows.sort(key=lambda r: (r["relative_path"], r["item_type"], r["member_path"], r["item_id"]))

    # Write outputs.
    csv_path = output_root / "source_files.csv"
    json_path = output_root / "source_files.json"
    errors_path = output_root / "inventory_errors.csv"
    report_path = output_root / "inventory_report.md"

    with tempfile.NamedTemporaryFile("w", delete=False, dir=output_root, newline="", encoding="utf-8") as tmp:
        writer = csv.DictWriter(tmp, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
        tmp_name = tmp.name
    os.replace(tmp_name, csv_path)

    atomic_write_json(json_path, {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "root": str(root),
        "item_count": len(rows),
        "file_count": sum(r["item_type"] == "file" for r in rows),
        "archive_count": sum(r["item_type"] == "archive" for r in rows),
        "archive_member_count": sum(r["item_type"] == "archive_member" for r in rows),
        "failure_count": len(failures),
        "items": rows,
    })

    # Errors CSV.
    with tempfile.NamedTemporaryFile("w", delete=False, dir=output_root, newline="", encoding="utf-8") as tmp:
        writer = csv.DictWriter(tmp, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in failures:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
        tmp_name = tmp.name
    os.replace(tmp_name, errors_path)

    # Report.
    lines = [
        "# Training Corpus Inventory",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Host: {socket.gethostname()}",
        f"Root: `{root}`",
        "",
        "## Summary",
        "",
        f"- Items: {len(rows)}",
        f"- Files: {sum(r['item_type'] == 'file' for r in rows)}",
        f"- Archives: {sum(r['item_type'] == 'archive' for r in rows)}",
        f"- Archive members: {sum(r['item_type'] == 'archive_member' for r in rows)}",
        f"- Failures: {len(failures)}",
        "",
        "## Status counts",
        "",
    ]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    for status, count in sorted(counts.items()):
        lines.append(f"- {status}: {count}")
    lines.extend(["", "## Failures", ""])
    if failures:
        for row in failures:
            lines.append(f"- `{row['relative_path']}` ({row['status']}): {row['error']}")
    else:
        lines.append("- none")
    lines.append("")
    atomic_write_text(report_path, "\n".join(lines))

    append_jsonl(
        output_root / "inventory_attempts.jsonl",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": "inventory",
            "root": str(root),
            "item_count": len(rows),
            "failure_count": len(failures),
        },
    )

    print(f"csv={csv_path}")
    print(f"json={json_path}")
    print(f"errors={errors_path}")
    print(f"report={report_path}")
    print(f"items={len(rows)} failures={len(failures)}")

    # Nonzero if any corrupt/failed/unsupported items.
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
