"""Shared helpers for training-corpus acquisition and inventory scripts.

These helpers are intentionally dependency-light (standard library plus PyYAML
for YAML registers) so they can run on an HPC login/transfer node.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

VALID_ACCESS_STATUSES = {
    "verified_public",
    "restricted_manual",
    "gated_terms",
    "inaccessible",
    "unavailable",
    "unknown",
}

VALID_APPROVAL_STATUSES = {"unreviewed", "approved", "rejected"}

VALID_ARTIFACT_SCOPES = {
    "full",
    "partial",
    "processed",
    "benchmark",
    "metadata_only",
    "unknown",
}

VALID_DOWNLOAD_METHODS = {
    "direct_http",
    "http",
    "https",
    "git_lfs",
    "huggingface_cli",
    "zenodo_form",
    "google_drive",
    "manual",
    "none",
}

ALLOWED_DOWNLOAD_METHODS = {"direct_http", "http", "https"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    value = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TiB"


def path_is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def validate_source_id(source_id: Any) -> str:
    value = str(source_id).strip()
    if not value:
        raise ValueError("source_id must not be empty")
    if not SOURCE_ID_RE.fullmatch(value):
        raise ValueError(
            f"unsafe source_id {value!r}: use only letters, digits, underscore, and hyphen"
        )
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"unsafe source_id {value!r}")
    return value


def resolve_path(path: Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def ensure_under(path: Path, root: Path, label: str = "path") -> Path:
    resolved_path = resolve_path(path)
    resolved_root = resolve_path(root)
    if resolved_path != resolved_root and not path_is_inside(resolved_path, resolved_root):
        raise ValueError(f"{label} escapes its root: {resolved_path} is not under {resolved_root}")
    return resolved_path


def load_yaml_or_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to read YAML source registers; install PyYAML or use JSON"
        ) from exc
    return yaml.safe_load(text)


def normalize_source(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("each source entry must be a mapping")

    def get(*keys: str, default: Any = None) -> Any:
        for key in keys:
            if key in raw and raw.get(key) is not None:
                return raw.get(key)
        return default

    size = get("published_size_bytes", "size_bytes", "size", "published_size")
    if isinstance(size, str):
        size = size.strip()
        if size == "":
            size = None
        else:
            try:
                size = int(size)
            except ValueError:
                # Keep unparseable values as strings rather than crashing.
                pass

    requires = get("requires_manual_approval", "manual_approval", "manual_review", default=False)
    if isinstance(requires, str):
        requires = requires.strip().lower() in {"1", "true", "yes", "y", "on"}

    record = {
        "source_id": str(get("source_id", "id", default="")).strip(),
        "canonical_name": str(get("canonical_name", "name", "title", default="")).strip(),
        "acronym": str(get("acronym", default="")).strip(),
        "category": str(get("category", "type", default="")).strip(),
        "paper_reference": str(get("paper_reference", "paper", "citation", default="")).strip(),
        "source_url": str(get("source_url", "url", "project_url", default="")).strip(),
        "artifact_url": str(get("artifact_url", "download_url", "direct_url", default="")).strip(),
        "artifact_name": str(get("artifact_name", "filename", "file", default="")).strip(),
        "release": str(get("release", "version", default="")).strip(),
        "format": str(get("format", "file_format", default="")).strip(),
        "published_size_bytes": size,
        "published_sha256": str(get("published_sha256", "sha256", "checksum", default="")).strip(),
        "published_md5": str(get("published_md5", "md5", default="")).strip(),
        "license": str(get("license", "terms", "license_terms", default="")).strip(),
        "access_status": str(get("access_status", "status", "availability", default="unknown")).strip(),
        "artifact_scope": str(get("artifact_scope", "scope", default="unknown")).strip(),
        "approval_status": str(get("approval_status", "approval", default="unreviewed")).strip(),
        "requires_manual_approval": bool(requires),
        "download_method": str(get("download_method", "method", "access_method", default="none")).strip(),
        "supports_resume": get("supports_resume", default=None),
        "notes": str(get("notes", "note", default="")).strip(),
        "evidence": str(get("evidence", default="")).strip(),
    }
    if record["artifact_url"] == "None":
        record["artifact_url"] = ""
    if record["source_url"] == "None":
        record["source_url"] = ""
    if record["supports_resume"] is None:
        record["supports_resume"] = record["download_method"] in ALLOWED_DOWNLOAD_METHODS
    elif isinstance(record["supports_resume"], str):
        record["supports_resume"] = record["supports_resume"].strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
    else:
        record["supports_resume"] = bool(record["supports_resume"])
    return record


def load_source_register(path: Path) -> list[dict[str, Any]]:
    raw = load_yaml_or_json(path)
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, Mapping):
        for key in ("sources", "datasets", "entries", "artifacts"):
            if isinstance(raw.get(key), list):
                entries = raw[key]
                break
        else:
            # Allow a mapping keyed by source id.
            entries = list(raw.values())
    else:
        raise ValueError("source register must be a list or mapping")
    return [normalize_source(item) for item in entries]


def validate_source_register(sources: Iterable[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    source_list = list(sources)
    for index, source in enumerate(source_list, start=1):
        sid = str(source.get("source_id", "")).strip()
        if not sid:
            errors.append(f"entry {index}: missing source_id")
        elif sid in seen:
            errors.append(f"entry {index}: duplicate source_id {sid!r}")
        else:
            try:
                validate_source_id(sid)
            except ValueError as exc:
                errors.append(f"entry {index}: {exc}")
        seen.add(sid)
        status = str(source.get("access_status", "unknown"))
        if status not in VALID_ACCESS_STATUSES:
            errors.append(f"{sid or index}: invalid access_status {status!r}")
        approval = str(source.get("approval_status", "unreviewed"))
        if approval not in VALID_APPROVAL_STATUSES:
            errors.append(f"{sid or index}: invalid approval_status {approval!r}")
        scope = str(source.get("artifact_scope", "unknown"))
        if scope not in VALID_ARTIFACT_SCOPES:
            errors.append(f"{sid or index}: invalid artifact_scope {scope!r}")
        method = str(source.get("download_method", "none"))
        if method not in VALID_DOWNLOAD_METHODS:
            errors.append(f"{sid or index}: invalid download_method {method!r}")
        url = str(source.get("artifact_url", "")).strip()
        if url:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                errors.append(f"{sid or index}: artifact_url is not an http(s) URL: {url!r}")
        size = source.get("published_size_bytes")
        if size not in (None, ""):
            try:
                if int(size) < 0:
                    errors.append(f"{sid or index}: negative published_size_bytes")
            except (TypeError, ValueError):
                errors.append(f"{sid or index}: published_size_bytes must be an integer")
    return errors


def download_allowed(source: Mapping[str, Any]) -> tuple[bool, str]:
    if str(source.get("access_status")) != "verified_public":
        return False, f"access_status is {source.get('access_status')!r}, not verified_public"
    if str(source.get("approval_status")) != "approved":
        return False, f"approval_status is {source.get('approval_status')!r}, not approved"
    if bool(source.get("requires_manual_approval")):
        return False, "requires_manual_approval is true"
    url = str(source.get("artifact_url", "")).strip()
    if not url:
        return False, "no artifact_url"
    method = str(source.get("download_method", "none"))
    if method not in ALLOWED_DOWNLOAD_METHODS:
        return False, f"download_method {method!r} is not a supported direct HTTP method"
    return True, "approved public HTTP artifact"


def stable_id(*parts: str) -> str:
    payload = "\x1f".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def is_git_checkout(path: Path) -> bool:
    return (path / ".git").exists() or (path.parent / ".git").exists()


def disk_usage_free(path: Path) -> int:
    target = path if path.exists() else path.parent
    while not target.exists() and target.parent != target:
        target = target.parent
    return shutil.disk_usage(target).free
