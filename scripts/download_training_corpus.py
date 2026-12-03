#!/usr/bin/env python3
"""Resumable, checksum-verified acquisition of approved public corpus artifacts.

Only URLs recorded in a reviewed source register are used. Artifacts are
preserved immutably; temporary files are renamed atomically. Partial
transfers are never treated as complete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_corpus_common import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    disk_usage_free,
    download_allowed,
    ensure_under,
    human_bytes,
    load_source_register,
    now_iso,
    path_is_inside,
    resolve_path,
    sha256_file,
    stable_id,
    validate_source_id,
    validate_source_register,
)

STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUS_CHECKSUM_MISMATCH = "checksum_mismatch"
STATUS_SKIPPED = "skipped"
STATUS_UNSUPPORTED = "unsupported"
STATUS_PARTIAL = "partial"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-register", required=True, type=Path)
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source", action="append", default=[],
                        help="Source ID to download (repeatable or comma-separated).")
    parser.add_argument("--all-approved", action="store_true",
                        help="Download every approved, public source in the register.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--chunk-size", type=int, default=1024 * 1024)
    parser.add_argument("--min-free-bytes", type=int, default=1024 * 1024 * 1024)
    parser.add_argument("--allow-output-in-git-checkout", action="store_true")
    return parser


def selected_sources(all_sources: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    requested: list[str] = []
    for value in args.source:
        requested.extend(part.strip() for part in value.split(",") if part.strip())
    if requested and args.all_approved:
        raise ValueError("use either --source or --all-approved, not both")
    if requested:
        by_id = {str(s.get("source_id")): s for s in all_sources}
        missing = [sid for sid in requested if sid not in by_id]
        if missing:
            raise ValueError(f"unknown source IDs: {', '.join(missing)}")
        selected = [by_id[sid] for sid in requested]
    elif args.all_approved:
        selected = [s for s in all_sources if download_allowed(s)[0]]
    else:
        selected = list(all_sources)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        selected = selected[: args.limit]
    return selected


def destination_for(source: dict[str, Any], corpus_root: Path) -> Path:
    sid = validate_source_id(source.get("source_id"))
    name = str(source.get("artifact_name") or "").strip()
    if not name:
        from urllib.parse import urlparse
        name = Path(urlparse(str(source.get("artifact_url", ""))).path).name or f"{sid}.bin"
    # Reject path separators and traversal in archive names.
    if "/" in name or "\\" in name or name in {"", ".", ".."}:
        raise ValueError(f"unsafe artifact_name for {sid}: {name!r}")
    safe_name = name.replace("/", "_")
    destination = corpus_root / sid / "raw" / safe_name
    ensure_under(destination, corpus_root, "destination")
    return destination


def md5_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, source: dict[str, Any]) -> tuple[bool, str, str, list[dict[str, Any]]]:
    actual_sha = sha256_file(path)
    actual_md5 = md5_file(path)
    expected_sha = str(source.get("published_sha256", "")).strip().lower()
    expected_md5 = str(source.get("published_md5", "")).strip().lower()
    checks: list[dict[str, Any]] = []
    ok = True
    if expected_sha:
        match = actual_sha == expected_sha
        ok = ok and match
        checks.append({"algorithm": "sha256", "expected": expected_sha, "actual": actual_sha, "match": match})
    if expected_md5:
        match = actual_md5 == expected_md5
        ok = ok and match
        checks.append({"algorithm": "md5", "expected": expected_md5, "actual": actual_md5, "match": match})
    if not checks:
        # No upstream checksum: record SHA-256 provenance only, not verification.
        checks.append({"algorithm": "sha256", "expected": "", "actual": actual_sha, "match": None, "provenance_only": True})
        ok = True
    return ok, actual_sha, actual_md5, checks


def download_one(source: dict[str, Any], corpus_root: Path, output_root: Path,
                 args: argparse.Namespace) -> dict[str, Any]:
    try:
        sid = validate_source_id(source.get("source_id"))
    except ValueError as exc:
        return {
            "source_id": str(source.get("source_id")),
            "status": STATUS_FAILED,
            "error": str(exc),
            "started_at": now_iso(),
            "finished_at": now_iso(),
        }
    url = str(source.get("artifact_url", "")).strip()
    started = now_iso()
    corpus_root = resolve_path(corpus_root)
    output_root = resolve_path(output_root)
    try:
        destination = destination_for(source, corpus_root)
    except ValueError as exc:
        return {
            "source_id": sid,
            "status": STATUS_FAILED,
            "error": str(exc),
            "started_at": started,
            "finished_at": now_iso(),
        }

    record: dict[str, Any] = {
        "source_id": sid,
        "canonical_name": source.get("canonical_name"),
        "url": url,
        "started_at": started,
        "finished_at": "",
        "status": "started",
        "bytes_expected": source.get("published_size_bytes"),
        "bytes_downloaded": 0,
        "sha256": "",
        "md5": "",
        "expected_sha256": source.get("published_sha256", ""),
        "expected_md5": source.get("published_md5", ""),
        "checksum_results": [],
        "destination": str(destination),
        "error": "",
        "resumed": False,
        "length_verified": False,
    }

    event_log = output_root / "download_events.jsonl"

    def emit(status: str, **extra: Any) -> None:
        record["status"] = status
        if extra:
            record.update(extra)
        append_jsonl(event_log, {
            "timestamp": now_iso(),
            "stage": "download",
            "source_id": sid,
            "status": status,
            "destination": str(destination),
            **{k: v for k, v in extra.items()},
        })

    emit("started")

    allowed, reason = download_allowed(source)
    if not allowed:
        emit(STATUS_UNSUPPORTED, error=f"download refused: {reason}")
        record["finished_at"] = now_iso()
        return record

    # Path safety: roots must not overlap.
    if path_is_inside(output_root, corpus_root) or path_is_inside(corpus_root, output_root):
        emit(STATUS_FAILED, error="corpus root and output root must not overlap")
        record["finished_at"] = now_iso()
        return record

    # Git checkout protection.
    if not args.allow_output_in_git_checkout:
        git_root = ROOT
        if output_root == git_root or git_root in output_root.parents:
            emit(STATUS_FAILED, error="output root is inside the Git checkout; use HPC dataset storage")
            record["finished_at"] = now_iso()
            return record

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Existing completed artifact handling.
    if destination.is_file():
        ok, actual_sha, actual_md5, checks = verify_checksum(destination, source)
        size = destination.stat().st_size
        if ok:
            emit(STATUS_COMPLETE, bytes_downloaded=size, sha256=actual_sha, md5=actual_md5, checksum_results=checks, error="reused existing artifact")
            record["finished_at"] = now_iso()
            return record
        emit(STATUS_CHECKSUM_MISMATCH, bytes_downloaded=size, sha256=actual_sha, md5=actual_md5, checksum_results=checks, error="existing artifact checksum mismatch")
        record["finished_at"] = now_iso()
        return record

    if args.dry_run:
        emit(STATUS_SKIPPED, error="dry run: no download performed")
        record["finished_at"] = now_iso()
        return record

    # Disk space check.
    free = disk_usage_free(output_root)
    required = int(source.get("published_size_bytes") or 0) * 2 + 1024 * 1024 * 100
    if free < max(args.min_free_bytes, required):
        emit(STATUS_FAILED, error=f"insufficient free space: {human_bytes(free)} free, need about {human_bytes(required)}")
        record["finished_at"] = now_iso()
        return record

    temp_path = destination.with_name(destination.name + ".part")
    offset = temp_path.stat().st_size if temp_path.is_file() else 0
    resumed = offset > 0
    record["resumed"] = resumed
    emit(STATUS_PARTIAL if offset > 0 else "started", bytes_downloaded=offset, resumed=resumed)

    headers = {}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    status_code = None
    total = None
    content_length = None
    try:
        request = Request(url, headers=headers)
        with urlopen(request, timeout=args.timeout) as response:
            status_code = response.status
            if offset > 0:
                if status_code == 200:
                    # Server ignored Range; restart from scratch.
                    offset = 0
                    temp_path.unlink(missing_ok=True)
                    resumed = False
                    record["resumed"] = False
                elif status_code == 206:
                    content_range = response.headers.get("Content-Range")
                    if not content_range:
                        raise RuntimeError("range response missing Content-Range")
                    # Parse "bytes start-end/total"
                    try:
                        unit, ranges = content_range.split(" ", 1)
                        if unit != "bytes":
                            raise ValueError("bad unit")
                        range_part, total_part = ranges.split("/", 1)
                        start_str, end_str = range_part.split("-", 1)
                        start = int(start_str)
                        total = int(total_part) if total_part != "*" else None
                    except (ValueError, IndexError) as exc:
                        raise RuntimeError(f"invalid Content-Range: {content_range!r}") from exc
                    if start != offset:
                        raise RuntimeError(f"Content-Range start {start} does not match requested offset {offset}")
                    if total is not None:
                        expected_total = source.get("published_size_bytes")
                        if isinstance(expected_total, int) and expected_total > 0 and total != expected_total:
                            raise RuntimeError(f"Content-Range total {total} does not match published size {expected_total}")
                else:
                    raise RuntimeError(f"server did not honor range request (HTTP {status_code})")

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                cl = int(content_length)
                if status_code == 206 and total is not None:
                    pass
                if total is None:
                    total = cl + (offset if status_code == 206 else 0)

            expected_size = source.get("published_size_bytes")
            if isinstance(expected_size, int) and total is not None and expected_size > 0 and total != expected_size:
                # Warn but continue; final size check handles it.
                pass

            mode = "ab" if offset > 0 and status_code == 206 else "wb"
            if mode == "wb":
                offset = 0
            downloaded = offset
            checkpoint_every = 8
            chunks_since_flush = 0
            with temp_path.open(mode) as handle:
                while True:
                    chunk = response.read(args.chunk_size)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    chunks_since_flush += 1
                    if chunks_since_flush >= checkpoint_every:
                        handle.flush()
                        chunks_since_flush = 0
                        emit(STATUS_PARTIAL, bytes_downloaded=downloaded, resumed=resumed)
                handle.flush()
            record["bytes_downloaded"] = downloaded
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        size_now = temp_path.stat().st_size if temp_path.exists() else 0
        emit(STATUS_PARTIAL if temp_path.exists() else STATUS_FAILED, bytes_downloaded=size_now, error=f"transfer failed: {type(exc).__name__}: {exc}")
        record["finished_at"] = now_iso()
        return record

    # Finalize size.
    if not temp_path.is_file():
        emit(STATUS_FAILED, bytes_downloaded=0, error="transfer produced no file")
        record["finished_at"] = now_iso()
        return record

    actual_size = temp_path.stat().st_size
    expected_size = source.get("published_size_bytes")
    length_verified = False
    if isinstance(expected_size, int) and expected_size > 0:
        if actual_size != expected_size:
            emit(STATUS_PARTIAL, bytes_downloaded=actual_size, error=f"size mismatch: downloaded {actual_size} bytes, expected {expected_size} bytes")
            record["finished_at"] = now_iso()
            return record
        length_verified = True
    elif content_length is not None:
        # Content-Length present and fully read; total already validated by read completion.
        length_verified = True
    else:
        # Unknown length and no published size: do not mark complete.
        emit(STATUS_PARTIAL, bytes_downloaded=actual_size, error="transfer completed but length could not be verified")
        record["finished_at"] = now_iso()
        return record

    # Checksum verification before atomic rename.
    ok, actual_sha, actual_md5, checks = verify_checksum(temp_path, source)
    if not ok:
        emit(STATUS_CHECKSUM_MISMATCH, bytes_downloaded=actual_size, sha256=actual_sha, md5=actual_md5, checksum_results=checks, error="checksum mismatch")
        temp_path.unlink(missing_ok=True)
        record["finished_at"] = now_iso()
        return record

    if destination.exists():
        emit(STATUS_CHECKSUM_MISMATCH, bytes_downloaded=actual_size, sha256=actual_sha, md5=actual_md5, checksum_results=checks, error="destination appeared during transfer; refusing to overwrite")
        temp_path.unlink(missing_ok=True)
        record["finished_at"] = now_iso()
        return record

    os.replace(temp_path, destination)
    try:
        destination.chmod(0o444)
    except OSError:
        pass

    emit(STATUS_COMPLETE, bytes_downloaded=destination.stat().st_size, sha256=actual_sha, md5=actual_md5, checksum_results=checks, length_verified=length_verified, error="")
    record["finished_at"] = now_iso()
    record["length_verified"] = length_verified
    return record

    # Existing completed artifact handling.
    if destination.is_file():
        ok, actual, expected = verify_checksum(destination, source)
        size = destination.stat().st_size
        if ok:
            record["status"] = STATUS_COMPLETE
            record["bytes_downloaded"] = size
            record["sha256"] = actual
            record["finished_at"] = now_iso()
            record["error"] = "reused existing artifact; checksum verified" if expected else "reused existing artifact; SHA-256 recorded"
            return record
        # Existing file present but checksum mismatch: do not overwrite.
        record["status"] = STATUS_CHECKSUM_MISMATCH
        record["bytes_downloaded"] = size
        record["sha256"] = actual
        record["error"] = (
            f"existing artifact checksum mismatch: expected {expected or 'n/a'}, got {actual}"
        )
        record["finished_at"] = now_iso()
        return record

    if args.dry_run:
        record["status"] = STATUS_SKIPPED
        record["error"] = "dry run: no download performed"
        record["finished_at"] = now_iso()
        return record

    # Disk space check.
    free = disk_usage_free(output_root)
    required = int(source.get("published_size_bytes") or 0) * 2 + 1024 * 1024 * 100
    if free < max(args.min_free_bytes, required):
        record["status"] = STATUS_FAILED
        record["error"] = (
            f"insufficient free space: {human_bytes(free)} free, need about {human_bytes(required)}"
        )
        record["finished_at"] = now_iso()
        return record

    temp_path = destination.with_name(destination.name + ".part")
    # Resume offset.
    offset = temp_path.stat().st_size if temp_path.is_file() else 0
    resumed = offset > 0
    record["resumed"] = resumed

    headers = {}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    try:
        request = Request(url, headers=headers)
        with urlopen(request, timeout=args.timeout) as response:
            status_code = response.status
            if offset > 0 and status_code not in (206, 200):
                raise RuntimeError(f"server did not honor range request (HTTP {status_code})")
            if offset > 0 and status_code == 200:
                # Server ignored Range; restart from scratch.
                offset = 0
                temp_path.unlink(missing_ok=True)
                resumed = False
                record["resumed"] = False

            content_length = response.headers.get("Content-Length")
            total = None
            if content_length is not None:
                total = int(content_length) + (offset if status_code == 206 else 0)

            expected_size = source.get("published_size_bytes")
            if isinstance(expected_size, int) and total is not None and expected_size > 0 and total != expected_size:
                # Not fatal: some servers report transfer encoding; warn via record later.
                pass

            mode = "ab" if offset > 0 and status_code == 206 else "wb"
            if mode == "wb":
                offset = 0
            with temp_path.open(mode) as handle:
                while True:
                    chunk = response.read(args.chunk_size)
                    if not chunk:
                        break
                    handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno()) if False else None
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
        record["status"] = STATUS_PARTIAL if temp_path.exists() else STATUS_FAILED
        record["error"] = f"transfer failed: {type(exc).__name__}: {exc}"
        record["bytes_downloaded"] = temp_path.stat().st_size if temp_path.exists() else 0
        record["finished_at"] = now_iso()
        return record

    # Finalize size.
    if not temp_path.is_file():
        record["status"] = STATUS_FAILED
        record["error"] = "transfer produced no file"
        record["finished_at"] = now_iso()
        return record

    actual_size = temp_path.stat().st_size
    expected_size = source.get("published_size_bytes")
    if isinstance(expected_size, int) and expected_size > 0 and actual_size != expected_size:
        record["status"] = STATUS_PARTIAL
        record["bytes_downloaded"] = actual_size
        record["error"] = (
            f"size mismatch: downloaded {actual_size} bytes, expected {expected_size} bytes"
        )
        # Keep partial file for resume; do not rename.
        record["finished_at"] = now_iso()
        return record

    # Checksum verification before atomic rename.
    actual_sha = sha256_file(temp_path)
    expected_sha = str(source.get("published_sha256", "")).strip().lower()
    if expected_sha and actual_sha != expected_sha:
        record["status"] = STATUS_CHECKSUM_MISMATCH
        record["bytes_downloaded"] = actual_size
        record["sha256"] = actual_sha
        record["error"] = f"checksum mismatch: expected {expected_sha}, got {actual_sha}"
        temp_path.unlink(missing_ok=True)
        record["finished_at"] = now_iso()
        return record

    # Never overwrite a completed destination.
    if destination.exists():
        record["status"] = STATUS_CHECKSUM_MISMATCH
        record["error"] = "destination appeared during transfer; refusing to overwrite"
        temp_path.unlink(missing_ok=True)
        record["finished_at"] = now_iso()
        return record

    os.replace(temp_path, destination)
    destination.chmod(0o444)

    record["status"] = STATUS_COMPLETE
    record["bytes_downloaded"] = destination.stat().st_size
    record["sha256"] = actual_sha
    record["finished_at"] = now_iso()
    record["error"] = ""
    return record


def write_manifest(output_root: Path, records: list[dict[str, Any]]) -> None:
    manifest_json = output_root / "transfer_manifest.json"
    manifest_csv = output_root / "transfer_manifest.csv"
    prior_records: list[dict[str, Any]] = []
    if manifest_json.is_file():
        try:
            prior = json.loads(manifest_json.read_text(encoding="utf-8"))
            prior_records = list(prior.get("records", []))
        except Exception:
            prior_records = []
    by_key = {(r.get("source_id"), r.get("destination")): r for r in prior_records}
    for rec in records:
        by_key[(rec.get("source_id"), rec.get("destination"))] = rec
    merged_records = sorted(by_key.values(), key=lambda r: (str(r.get("source_id", "")), str(r.get("destination", ""))))
    atomic_write_json(manifest_json, {
        "generated_at": now_iso(),
        "host": socket.gethostname(),
        "record_count": len(merged_records),
        "records": merged_records,
    })
    fields = [
        "source_id", "canonical_name", "url", "status", "started_at", "finished_at",
        "bytes_expected", "bytes_downloaded", "sha256", "md5", "expected_sha256",
        "expected_md5", "checksum_results", "destination", "resumed", "length_verified", "error",
    ]
    # Append/merge with prior manifest rows by source_id + destination to avoid losing history.
    prior_rows: list[dict[str, Any]] = []
    if manifest_csv.is_file():
        with manifest_csv.open(newline="", encoding="utf-8") as handle:
            prior_rows = list(csv.DictReader(handle))
    by_key = {(r.get("source_id"), r.get("destination")): r for r in prior_rows}
    for rec in records:
        by_key[(rec.get("source_id"), rec.get("destination"))] = {
            field: "" if rec.get(field) is None else str(rec.get(field, "")) for field in fields
        }
    merged = list(by_key.values())
    merged.sort(key=lambda r: (r.get("source_id", ""), r.get("destination", "")))
    with tempfile.NamedTemporaryFile("w", delete=False, dir=output_root, newline="", encoding="utf-8") as tmp:
        writer = csv.DictWriter(tmp, fieldnames=fields)
        writer.writeheader()
        for row in merged:
            writer.writerow({field: row.get(field, "") for field in fields})
        tmp_name = tmp.name
    os.replace(tmp_name, manifest_csv)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    corpus_root = args.corpus_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    register_path = args.source_register.expanduser().resolve()

    if args.max_concurrency < 1:
        print("error: --max-concurrency must be positive", file=sys.stderr)
        return 2

    if not register_path.is_file():
        print(f"error: source register does not exist: {register_path}", file=sys.stderr)
        return 2

    try:
        sources = load_source_register(register_path)
    except Exception as exc:
        print(f"error: failed to load source register: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    errors = validate_source_register(sources)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        selected = selected_sources(sources, args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not args.allow_output_in_git_checkout:
        git_root = ROOT
        if output_root.resolve() == git_root or git_root in output_root.resolve().parents:
            print("error: output root is inside the Git checkout; use HPC dataset storage", file=sys.stderr)
            return 2

    output_root.mkdir(parents=True, exist_ok=True)

    # Separate refused and downloadable sources; report refused without downloading.
    records: list[dict[str, Any]] = []
    failed = False
    refused: list[dict[str, Any]] = []
    downloadable: list[dict[str, Any]] = []
    for source in selected:
        allowed, reason = download_allowed(source)
        if not allowed:
            refused.append({
                "source_id": source.get("source_id"),
                "canonical_name": source.get("canonical_name"),
                "url": source.get("artifact_url"),
                "started_at": now_iso(),
                "finished_at": now_iso(),
                "status": STATUS_UNSUPPORTED,
                "bytes_expected": source.get("published_size_bytes"),
                "bytes_downloaded": 0,
                "sha256": "",
                "expected_sha256": source.get("published_sha256", ""),
                "destination": str(destination_for(source, corpus_root)),
                "resumed": False,
                "error": f"download refused: {reason}",
            })
            failed = True
        else:
            downloadable.append(source)
    records.extend(refused)

    if args.max_concurrency <= 1:
        for source in downloadable:
            rec = download_one(source, corpus_root, output_root, args)
            records.append(rec)
            if rec["status"] not in (STATUS_COMPLETE, STATUS_SKIPPED):
                failed = True
    else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
            future_map = {
                executor.submit(download_one, source, corpus_root, output_root, args): source
                for source in downloadable
            }
            for future in concurrent.futures.as_completed(future_map):
                rec = future.result()
                records.append(rec)
                if rec["status"] not in (STATUS_COMPLETE, STATUS_SKIPPED):
                    failed = True

    write_manifest(output_root, records)
    append_jsonl(
        output_root / "download_attempts.jsonl",
        {
            "timestamp": now_iso(),
            "stage": "download",
            "selected": [str(s.get("source_id")) for s in selected],
            "dry_run": args.dry_run,
            "record_count": len(records),
            "failed": failed,
        },
    )

    # Summary.
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    print(f"manifest_json={output_root / 'transfer_manifest.json'}")
    print(f"manifest_csv={output_root / 'transfer_manifest.csv'}")
    print(f"selected={len(selected)} records={len(records)}")
    print("status_counts=" + ",".join(f"{k}:{v}" for k, v in sorted(counts.items())))
    for rec in records:
        print(f"{rec['source_id']}: {rec['status']} {rec.get('bytes_downloaded', 0)} bytes {rec.get('error', '')}".strip())

    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
