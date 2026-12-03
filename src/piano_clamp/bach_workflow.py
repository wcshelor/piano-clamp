"""Checkpointed XML-native Bach passages and a three-composer analysis.

Inputs are read-only. Per-item checkpoints are atomic and content-addressed;
failed items are retried, while verified successes survive process interruption.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .corpus_coverage import expand_path, read_csv
from .data_loading import resolve_corpus_asset
from .embedding_io import content_hash, read_embedding_bundle, sha256_path, write_embedding_bundle
from .features import FEATURE_FIELDS, extract_musicxml_features
from .metadata import git_commit
from .passage_generation import stable_passage_id
from .prepare import crop_musicxml, mxl_musicxml

BACH = "Johann Sebastian Bach"
COMPOSERS = {BACH, "Frédéric Chopin", "Wolfgang Amadeus Mozart"}
WINDOWS = (4, 8, 16)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_csv(path, rows, fields=None):
    path = Path(path)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def workflow_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".workflow.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another workflow is using {root}; wait for it to finish") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def checked_bundle(path, expected, *, prompts=False):
    """Require compatible provenance and a proven table/matrix association."""
    path = Path(path)
    matrix, rows, meta = read_embedding_bundle(path)
    for key in ("model_space", "checkpoint_hash", "CLaMP_repository_commit", "normalization"):
        if not expected.get(key) or meta.get(key) != expected[key]:
            raise ValueError(f"{path}: incompatible or missing {key}")
    if meta.get("id_field") != ("prompt_id" if prompts else "passage_id"):
        raise ValueError(f"{path}: not the requested {'prompt' if prompts else 'passage'} bundle")
    if not prompts:
        material = meta.get("source_material")
        if material not in ("score", "symbolic") and not (
                material in (None, "") and meta.get("stage") == "passages_symbolic"):
            raise ValueError(f"{path}: source material is not score notation")
    successful = [r for r in rows if str(r.get("embedding_row", "")).strip()]
    if not prompts and any(r.get("source_material") not in (None, "", "score", "symbolic") or
                           r.get("embedding_modality") not in (None, "", "score", "symbolic") for r in successful):
        raise ValueError(f"{path}: mixed or incompatible row source materials")
    if sorted(int(r["embedding_row"]) for r in successful) != list(range(len(matrix))):
        raise ValueError(f"{path}: invalid table/matrix association")
    if (matrix.ndim != 2 or matrix.shape[1] != 768 or not np.isfinite(matrix).all()
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)):
        raise ValueError(f"{path}: invalid or unnormalized vectors")
    if meta.get("embedding_sha256") != sha256_path(path / meta["matrix_file"]):
        raise ValueError(f"{path}: matrix checksum mismatch")
    return matrix, successful, meta


class BachWorkflow:
    def __init__(self, *, root, config, manifest, reference, reference_features,
                 prompts, inventory, inventory_output, reuse=(), chunk_size=25,
                 phase="prepare", device="cuda", limit_works=None, repo=None):
        self.root = Path(root).resolve()
        self.repo = Path(repo or Path(__file__).resolve().parents[2])
        self.config = dict(config)
        self.corpus = expand_path(str(config["corpus_root"]), directory=True)
        self.manifest = expand_path(str(manifest))
        self.reference = expand_path(str(reference), directory=True)
        self.reference_features = expand_path(str(reference_features))
        self.prompts = expand_path(str(prompts), directory=True)
        self.inventory = expand_path(str(inventory))
        self.inventory_output = expand_path(str(inventory_output))
        self.reuse = [expand_path(str(p), directory=True) for p in reuse]
        self.chunk_size, self.phase, self.device = chunk_size, phase, device
        self.limit_works = limit_works
        if chunk_size < 1 or (limit_works is not None and limit_works < 1):
            raise ValueError("chunk size and work limit must be positive")
        # Fail on global inputs before creating the run directory or loading models.
        rows = read_csv(self.manifest)
        self.reference_feature_rows = read_csv(self.reference_features)
        if not self.reference_feature_rows or not {"passage_id", *FEATURE_FIELDS[:3]}.issubset(self.reference_feature_rows[0]):
            raise ValueError("reference feature CSV lacks passage_id or MusicXML feature columns")
        if "source_passage_count" in self.reference_feature_rows[0]:
            raise ValueError("reference features must be per passage, not work-level averages")
        self.inventory_data = json.loads(self.inventory.read_text())
        self.rows = [r for r in rows if r.get("composer") in (BACH, "Bach") and
                     Path(r.get("score_path", "")).suffix.lower() in (".xml", ".musicxml", ".mxl")]
        if not self.rows:
            raise ValueError(f"no Bach XML scores in {self.manifest}")
        if any(not r.get("work_id") or not r.get("score_path") for r in self.rows):
            raise ValueError("Bach rows require work_id and score_path")
        if limit_works:
            ids = sorted({r["work_id"] for r in self.rows})[:limit_works]
            self.rows = [r for r in self.rows if r["work_id"] in ids]
        reference_meta = json.loads((self.reference / "metadata.json").read_text())
        self.expected = {"model_space": "c2", "checkpoint_hash": config.get("checkpoint_sha256"),
                         "CLaMP_repository_commit": reference_meta.get("CLaMP_repository_commit"), "normalization": "l2"}
        if not config.get("normalize_embeddings", True):
            raise ValueError("workflow requires L2-normalized embeddings")
        # These also check all requested bundle inputs before any output write.
        self.reference_bundle = checked_bundle(self.reference, self.expected)
        self.prompt_bundle = checked_bundle(self.prompts, self.expected, prompts=True)
        if any(r.get("composer") not in COMPOSERS - {BACH} for r in self.reference_bundle[1]):
            raise ValueError("reference must contain only the clean Chopin/Mozart passage selection")
        if {r["composer"] for r in self.reference_bundle[1]} != COMPOSERS - {BACH}:
            raise ValueError("reference must contain both Chopin and Mozart")
        for source in (self.corpus, self.reference, self.prompts, *self.reuse):
            if self.root == source or source in self.root.parents or self.root in source.parents:
                raise ValueError(f"output root must be separate from input directory {source}")
        if any(self.root == p or self.root in p.parents for p in
               (self.manifest, self.reference_features, self.inventory)):
            raise ValueError("output root must not contain its input tables")
        self.failures, self.state = [], {}
        self.code_hash = content_hash([sha256_path(Path(__file__)),
            sha256_path(self.repo / "src/piano_clamp/prepare.py"),
            sha256_path(self.repo / "src/piano_clamp/features.py")])

    def save(self):
        atomic_json(self.root / "progress.json", self.state)

    def failure(self, stage, item, exc):
        entry = {"stage": stage, "item": str(item), "error": str(exc)}
        self.failures.append(entry)
        atomic_csv(self.root / "failures.csv", self.failures, ["stage", "item", "error"])
        print(f"[{stage}] {item}: {exc}", flush=True)
        return entry

    def item(self, stage, key, dependencies, produce):
        """Resume only if both dependencies and produced file bytes still match."""
        token = content_hash([self.code_hash, dependencies])
        path = self.root / "checkpoints" / stage / f"{content_hash(str(key))}.json"
        if path.is_file():
            try:
                saved = json.loads(path.read_text())
            except (ValueError, OSError):
                saved = {}
            if saved.get("input_hash") == token and all(
                    Path(p).is_file() and sha256_path(p) == h for p, h in saved.get("files", {}).items()):
                return saved["value"]
        value, files = produce()
        atomic_json(path, {"input_hash": token, "value": value,
                           "files": {str(p): sha256_path(p) for p in files}})
        return value

    def stage(self, name, action):
        started = time.monotonic()
        self.state["stages"][name] = {"status": "running"}
        self.save()
        try:
            value = action()
            self.state["stages"][name] = {"status": "complete", "seconds": round(time.monotonic() - started, 2), **value}
        except Exception as exc:
            self.failure(name, "stage", exc)
            self.state["stages"][name] = {"status": "failed", "error": str(exc)}
            self.save()
            raise
        self.save()
        print(f"[{name}] complete: {value}", flush=True)

    def validate(self):
        accepted, seen = [], {}
        for number, row in enumerate(self.rows, 1):
            try:
                source = resolve_corpus_asset(self.corpus, row["score_path"])
                source_hash = sha256_path(source)
                def inspect():
                    raw = mxl_musicxml(source.read_bytes()) if source.suffix.lower() == ".mxl" else source.read_bytes()
                    tree = ET.fromstring(raw)
                    parts = tree.findall("{*}part")
                    counts = [len(p.findall("{*}measure")) for p in parts]
                    if not counts or len(set(counts)) != 1:
                        raise ValueError("XML parts have absent or inconsistent measure counts")
                    lower, upper = int(row["bar_start"]), int(row["bar_end"])
                    if lower < 1 or upper < lower or upper > counts[0]:
                        raise ValueError(f"manifest bars {lower}-{upper} exceed XML's {counts[0]} measures")
                    crop_musicxml(raw, start_index=lower - 1, window_bars=min(4, upper - lower + 1))
                    return {**row, "composer": BACH, "source_sha256": source_hash, "xml_measure_count": counts[0]}, []
                value = self.item("validate", row["work_id"] + "|" + row["score_path"], [row, source_hash], inspect)
                # Exact source aliases are deduplicated; ambiguous editions remain excluded.
                identity = row["work_id"]
                if identity in seen:
                    if seen[identity] != source_hash:
                        raise ValueError("multiple XML editions for one work; choose an explicit representative manifest")
                    continue
                seen[identity] = source_hash
                accepted.append(value)
            except Exception as exc:
                self.failure("validate", row.get("work_id", number), exc)
        # Quarantine every edition of a work with contradictory source checksums.
        conflicts = {f["item"] for f in self.failures if f["stage"] == "validate" and "multiple XML editions" in f["error"]}
        accepted = [r for r in accepted if r["work_id"] not in conflicts]
        # Identical score bytes under multiple IDs are one source, with explicit aliases.
        unique, aliases = {}, []
        for row in accepted:
            h = row["source_sha256"]
            if h in unique:
                aliases.append({"work_id": row["work_id"], "representative_work_id": unique[h]["work_id"], "source_sha256": h})
            else:
                unique[h] = row
        self.validated = list(unique.values())
        atomic_csv(self.root / "validated_scores.csv", self.validated)
        atomic_csv(self.root / "score_aliases.csv", aliases, ["work_id", "representative_work_id", "source_sha256"])
        if not self.validated:
            raise ValueError("no valid Bach XML scores; see failures.csv")
        return {"accepted_scores": len(self.validated), "excluded_rows": len(self.failures)}

    def prepare(self):
        self.passages = []
        raw_cache = {}
        for number, row in enumerate(self.validated, 1):
            for width in WINDOWS:
                for start in range(int(row["bar_start"]), int(row["bar_end"]) - width + 2, width // 2):
                    end = start + width - 1
                    record = {**row, "bar_start": start, "bar_end": end, "recording_id": "",
                        "passage_generation_method": f"fixed_{width}_bars_stride_{width // 2}",
                        "source_path": row["score_path"], "source_material": "score", "embedding_modality": "score"}
                    record["passage_id"] = stable_passage_id({**record, "source_collection": "bach_xml_v1"}, start, end)
                    try:
                        def materialize():
                            source = resolve_corpus_asset(self.corpus, row["score_path"])
                            if row["source_sha256"] not in raw_cache:
                                original = source.read_bytes()
                                if content_hash_bytes(original) != row["source_sha256"]:
                                    raise ValueError("source changed after validation; rerun to validate its new contents")
                                raw_cache[row["source_sha256"]] = (mxl_musicxml(original)
                                    if source.suffix.lower() == ".mxl" else original)
                            raw, _, _ = crop_musicxml(raw_cache[row["source_sha256"]], start_index=start - 1, window_bars=width)
                            h = content_hash_bytes(raw)
                            path = self.root / "prepared" / f"{h}.musicxml"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            if not path.is_file() or sha256_path(path) != h:
                                temporary = path.with_suffix(".tmp")
                                temporary.write_bytes(raw)
                                temporary.replace(path)
                            return {**record, "content_hash": h, "prepared_path": str(path)}, [path]
                        self.passages.append(self.item("prepare", record["passage_id"], record, materialize))
                    except Exception as exc:
                        self.failure("prepare", record["passage_id"], exc)
            print(f"[prepare] score {number}/{len(self.validated)}; {len(self.passages)} passages saved", flush=True)
        atomic_csv(self.root / "prepared_passages.csv", self.passages)
        if not self.passages:
            raise ValueError("no Bach passages could be prepared")
        return {"passages": len(self.passages), "unique_contents": len({r['content_hash'] for r in self.passages})}

    def features(self):
        self.feature_rows = []
        eligible = []
        for index, row in enumerate(self.passages, 1):
            try:
                def extract():
                    return {**row, **extract_musicxml_features(Path(row["prepared_path"]))}, []
                self.feature_rows.append(self.item("features", row["passage_id"], row, extract))
                eligible.append(row)
            except Exception as exc:
                self.failure("features", row["passage_id"], exc)
            if index == 1 or index % 100 == 0 or index == len(self.passages):
                print(f"[features] {index}/{len(self.passages)}; {len(eligible)} usable", flush=True)
        self.passages = eligible
        atomic_csv(self.root / "bach_features.csv", self.feature_rows)
        if not self.passages:
            raise ValueError("no Bach passages have valid features")
        return {"successes": len(eligible), "excluded_passages": self.state['stages']['prepare']['passages'] - len(eligible)}

    def vector_path(self, h):
        return self.root / "embeddings/passages/.resume/vectors" / f"{h}.npy"

    def vector_valid(self, h):
        path = self.vector_path(h)
        if not path.is_file():
            return False
        try:
            vector = np.load(path, allow_pickle=False)
            provenance = json.loads(path.with_suffix(".json").read_text())
            return (provenance.get("model") == self.expected and provenance.get("sha256") == sha256_path(path)
                    and vector.shape == (768,) and np.isfinite(vector).all()
                    and bool(np.isclose(np.linalg.norm(vector), 1, atol=1e-4)))
        except (ValueError, OSError):
            return False

    def save_vector(self, h, vector):
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape != (768,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
            raise ValueError("backend produced an invalid embedding")
        vector = vector / np.linalg.norm(vector)
        path = self.vector_path(h)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=h + ".", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.save(handle, vector, allow_pickle=False)
            os.replace(name, path)
            atomic_json(path.with_suffix(".json"), {"model": self.expected, "sha256": sha256_path(path), "content_hash": h})
        finally:
            Path(name).unlink(missing_ok=True)

    def reuse_vectors(self):
        paths = self.reuse or [Path(a["path"]) for a in self.inventory_data.get("artifacts", [])
            if a.get("kind") == "passages_symbolic" and int(a.get("row_count") or 0) > 0]
        wanted = {r["content_hash"] for r in self.passages}
        reused = 0
        checked = set()
        for source in paths:
            source = source.resolve()
            if source in checked:
                continue
            checked.add(source)
            if not source.is_dir():
                self.failure("reuse", source, ValueError("inventory bundle not available"))
                continue
            try:
                matrix, rows, _ = checked_bundle(source, self.expected)
                for row in rows:
                    h = row.get("content_hash", "")
                    if h in wanted and not self.vector_valid(h):
                        self.save_vector(h, matrix[int(row["embedding_row"])])
                        reused += 1
            except Exception as exc:
                self.failure("reuse", source, exc)
        pending = sum(not self.vector_valid(h) for h in wanted)
        plan = {"eligible_passages": len(self.passages), "unique_contents": len(wanted),
                "newly_reused": reused, "pending_embeddings": pending,
                "note": "CPU preflight only; no model loaded. Request at most one GPU after a representative pilot."}
        atomic_json(self.root / "embedding_plan.json", plan)
        return plan

    def embed(self):
        sources = {r["content_hash"]: Path(r["prepared_path"]) for r in self.passages}
        pending = [h for h in sources if not self.vector_valid(h)]
        if pending:
            from .clamp_backend import ClampBackend
            vendor = Path(self.config["vendor_root"])
            if git_commit(vendor) != self.expected["CLaMP_repository_commit"]:
                raise ValueError("CLaMP vendor commit differs from the reference embeddings")
            if sha256_path(self.config["checkpoint_path"]) != self.expected["checkpoint_hash"]:
                raise ValueError("checkpoint checksum differs from reference embeddings")
            backend = ClampBackend({**self.config, "device": self.device}, model_space="c2")
            (self.root / "logs").mkdir(exist_ok=True)
            for start in range(0, len(pending), self.chunk_size):
                chunk = pending[start:start + self.chunk_size]
                try:
                    with tempfile.TemporaryDirectory(prefix="bach-inference-", dir=self.root) as temp:
                        vectors, errors = backend.embed_symbolic({h: sources[h] for h in chunk},
                            workspace=Path(temp) / "backend", log_path=self.root / "logs/embed.log")
                    for h in chunk:
                        if h in vectors:
                            self.save_vector(h, vectors[h])
                        else:
                            self.failure("embed", h, ValueError(errors.get(h, "backend returned no vector")))
                except Exception as exc:
                    self.failure("embed", f"chunk_{start // self.chunk_size + 1}", exc)
                    # A runtime failure can affect every later chunk (e.g. OOM).
                    # Preserve successes and stop this inference phase for diagnosis.
                    break
                self.state["stages"]["embed"].update(
                    cached=sum(self.vector_valid(h) for h in sources), total=len(sources))
                self.save()
                print(f"[embed] checked {min(start + len(chunk), len(pending))}/{len(pending)} pending contents", flush=True)
        successful = [r for r in self.passages if self.vector_valid(r["content_hash"])]
        if not successful:
            raise ValueError("no Bach embeddings available; completed preparation/features are saved")
        rows = [{**r, "embedding_row": i, "status": "success"} for i, r in enumerate(successful)]
        matrix = np.stack([np.load(self.vector_path(r["content_hash"]), allow_pickle=False) for r in rows])
        self.publish(self.root / "embeddings/passages", matrix, rows, "bach")
        missing = len(self.passages) - len(successful)
        if missing:
            raise ValueError(f"{missing} passage embeddings still missing; partial bundle saved, rerun embed to retry")
        return {"successful_passages": len(rows), "unique_contents": len(sources)}

    def publish(self, path, matrix, rows, label):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        meta = {**self.expected, "stage": "passages_symbolic", "source_material": "score",
                "run_id": f"bach-workflow-{self.state['run_key'][:16]}-{label}",
                "prepared_cache_directory": str(self.root / "prepared"),
                "workflow_progress": str(self.root / "progress.json")}
        write_embedding_bundle(path, matrix, rows, matrix_filename="passage_embeddings.npy",
            table_filename="passage_embeddings.csv", fields=fields, id_field="passage_id", metadata=meta, force=True)

    def combine(self):
        matrix, rows, _ = checked_bundle(self.root / "embeddings/passages", self.expected)
        available = {r["passage_id"]: r["content_hash"] for r in self.passages}
        if {r["passage_id"]: r["content_hash"] for r in rows} != available:
            raise ValueError("Bach bundle is incomplete or stale; finish the embed phase first")
        reference_matrix, reference_rows, _ = self.reference_bundle
        feature_lookup = {}
        for r in self.reference_feature_rows:
            pid = r["passage_id"]
            if pid in feature_lookup:
                raise ValueError(f"duplicate reference feature passage ID: {pid}")
            feature_lookup[pid] = r
        combined_rows, features, vectors, seen = [], [], [], set()
        for source_rows, source_matrix, lookup in (
                (rows, matrix, {r['passage_id']: r for r in self.feature_rows}),
                (reference_rows, reference_matrix, feature_lookup)):
            for row in source_rows:
                pid = row["passage_id"]
                if pid in seen:
                    raise ValueError(f"duplicate passage ID across bundles: {pid}")
                seen.add(pid)
                width = int(row["bar_end"]) - int(row["bar_start"]) + 1
                if row.get("passage_generation_method") != f"fixed_{width}_bars_stride_{width // 2}" or width not in WINDOWS:
                    raise ValueError(f"{pid}: reference must use the same half-overlap 4/8/16-bar windows")
                if Path(row.get("score_path", "")).suffix.lower() not in (".xml", ".musicxml", ".mxl"):
                    raise ValueError(f"{pid}: reference passage is not XML-native")
                if pid not in lookup:
                    self.failure("combine", pid, ValueError("reference feature row missing; passage excluded"))
                    continue
                feature = lookup[pid]
                for name in ("content_hash", "bar_start", "bar_end", "work_id", "source_path"):
                    if feature.get(name) not in (None, "") and row.get(name) not in (None, "") and str(feature[name]) != str(row[name]):
                        raise ValueError(f"{pid}: feature provenance differs at {name}")
                combined_rows.append({**row, "embedding_row": len(vectors)})
                vectors.append(source_matrix[int(row["embedding_row"])])
                features.append({**feature, "passage_id": pid, "work_id": row["work_id"], "composer": row["composer"]})
        coverage = Counter(r["composer"] for r in combined_rows)
        if set(coverage) != COMPOSERS:
            raise ValueError("combined features/embeddings do not cover all three composers")
        window_coverage = Counter((r["composer"], int(r["bar_end"]) - int(r["bar_start"]) + 1) for r in combined_rows)
        if any(not window_coverage[c, w] for c in COMPOSERS for w in WINDOWS):
            raise ValueError("combined analysis needs successful 4/8/16-bar passages for each composer")
        self.publish(self.root / "combined/passages", np.stack(vectors), combined_rows, "combined")
        atomic_csv(self.root / "combined/features.csv", features)
        return {"coverage": dict(coverage), "passages": len(combined_rows)}

    def analyze(self):
        inputs = [self.root / "combined/features.csv", self.root / "combined/passages/metadata.json",
                  self.prompts / "metadata.json", self.repo / "scripts/feature_embedding_correlation_analysis.py"]
        token = [sha256_path(p) for p in [*inputs,
            self.prompts / self.prompt_bundle[2]["table_file"],
            self.prompts / self.prompt_bundle[2]["matrix_file"],
            self.root / "combined/passages/passage_embeddings.csv",
            self.root / "combined/passages/passage_embeddings.npy"]]
        def analysis():
            destination = self.root / "analysis"
            command = [sys.executable, str(self.repo / "scripts/feature_embedding_correlation_analysis.py"),
                "--feature-table", str(inputs[0]), "--passage-bundle", str(self.root / "combined/passages"),
                "--prompt-bundle", str(self.prompts), "--output-dir", str(destination),
                "--unit", "work_id", "--pca-components", "10"]
            with (self.root / "logs/analysis.log").open("a") as log:
                subprocess.run(command, check=True, cwd=self.repo, stdout=log, stderr=subprocess.STDOUT)
            files = sorted(destination.rglob("*.csv")) + sorted(destination.rglob("*.json"))
            return {"output": str(destination)}, files
        return self.item("analyze", "combined", token, analysis)

    def refresh_inventory(self):
        command = [sys.executable, str(self.repo / "scripts/inventory_hpc_embeddings.py")]
        for p in dict.fromkeys([*self.inventory_data.get("embedding_roots", []),
                              str(self.reference.parent), str(self.prompts.parent),
                              str(self.root / "embeddings"), str(self.root / "combined")]):
            command += ["--embedding-root", str(p)]
        roots = self.inventory_data.get("store_roots", [])
        if not roots:
            roots = [str(self.root / "embedding_store")]
        for p in roots:
            command += ["--store-root", str(p)]
        command += ["--output-dir", str(self.inventory_output)]
        subprocess.run(command, check=True, cwd=self.repo)

    def run(self):
        with workflow_lock(self.root):
            owner = {"corpus": str(self.corpus), "manifest": str(self.manifest),
                     "reference": str(self.reference), "reference_features": str(self.reference_features),
                     "prompts": str(self.prompts), "limit_works": self.limit_works, "model": self.expected}
            owner_path = self.root / "owner.json"
            if owner_path.is_file() and json.loads(owner_path.read_text()) != owner:
                raise ValueError("run directory belongs to different inputs; use its original arguments or a new output root")
            atomic_json(owner_path, owner)
            self.state = {"run_key": content_hash(owner), "phase": self.phase, "stages": {}, "status": "running"}
            self.save()
            code = 0
            try:
                self.stage("validate", self.validate)
                self.stage("prepare", self.prepare)
                self.stage("features", self.features)
                self.stage("reuse", self.reuse_vectors)
                if self.phase in ("embed", "all"):
                    self.stage("embed", self.embed)
                if self.phase in ("analyze", "all"):
                    self.stage("combine", self.combine)
                    (self.root / "logs").mkdir(exist_ok=True)
                    self.stage("analyze", self.analyze)
                self.state["status"] = ({"prepare": "ready_for_embedding", "embed": "ready_for_analysis"}.get(
                    self.phase, "complete_with_exclusions" if self.failures else "complete"))
            except KeyboardInterrupt:
                self.state["status"] = "interrupted"
                for stage in self.state["stages"].values():
                    if stage.get("status") == "running":
                        stage["status"] = "interrupted"
                code = 130
            except Exception:
                self.state["status"] = "needs_attention"
                (self.root / "logs").mkdir(exist_ok=True)
                (self.root / "logs/workflow_error.log").write_text(traceback.format_exc())
                code = 1
            finally:
                atomic_csv(self.root / "failures.csv", self.failures, ["stage", "item", "error"])
                self.save()
                # Final external operation, even after interrupted inference or publication.
                try:
                    self.refresh_inventory()
                    self.state["inventory"] = "refreshed"
                except Exception as exc:
                    self.state["inventory"] = f"refresh_failed: {exc}"
                    code = code or 1
                self.save()
            print(json.dumps(self.state, indent=2, ensure_ascii=False), flush=True)
            print(f"Progress: {self.root / 'progress.json'}; failures: {self.root / 'failures.csv'}", flush=True)
            return code


def content_hash_bytes(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()
