#!/usr/bin/env python
"""Run and compare reproducible local AIC2026 evaluation snapshots.

This is an evaluator only.  It calls the public KIS, Q&A, and TRAKE APIs and
does not alter their retrieval/ranking behavior or any prepared data/index.
The one deliberate runtime override is disabling KIS's persistent translation
cache: an evaluation run must not mutate an existing cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MANIFEST = ROOT / "benchmarks" / "aic2026_eval_manifest.json"
DEFAULT_SNAPSHOT = ROOT / "benchmarks" / "baselines" / "aic2026_local_baseline.json"
DEFAULT_POLICY = ROOT / "benchmarks" / "aic2026_gate_policy.json"
REQUIRED_CUTOFFS = (1, 5, 20, 50, 100)
SNAPSHOT_SCHEMA = "aic2026-local-evaluation-snapshot-v1"


try:
    from scripts import aic2026_eval_core as eval_core
except Exception:  # The runner can still explain --help if the core is absent.
    eval_core = None


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _video_id(value: Any) -> str:
    text = _clean(value)
    return text[:-4] if text.lower().endswith(".mp4") else text


def _keyframe_id(value: Any) -> str:
    text = _clean(value)
    try:
        return f"{int(text):03d}"
    except (TypeError, ValueError):
        return text


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n"
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
            temp_name = handle.name
        os.replace(temp_name, path)
    finally:
        if temp_name:
            try:
                Path(temp_name).unlink(missing_ok=True)
            except Exception:
                pass


def _resolve_path(value: str | Path, *, base: Path = ROOT) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    # Manifest paths are conventionally repository-relative.  The manifest
    # directory fallback keeps standalone manifests with sibling case files
    # convenient without turning ``benchmarks/foo`` into ``benchmarks/benchmarks/foo``.
    repository_relative = (ROOT / path).resolve()
    return repository_relative if repository_relative.exists() else (base / path).resolve()


def _load_case_file(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        return [dict(row) for row in payload["cases"]]
    raise ValueError(f"{path} must contain a JSON list or an object with cases")


def _section_cases(manifest: dict[str, Any], suite: str, manifest_path: Path) -> list[dict[str, Any]]:
    section = manifest.get(suite, {})
    if isinstance(section, list):
        rows = section
    elif isinstance(section, dict):
        rows = section.get("cases")
        if rows is None:
            source = section.get("cases_file") or section.get("source") or section.get("path")
            if isinstance(source, dict):
                source = source.get("path") or source.get("file")
            if source:
                rows = _load_case_file(_resolve_path(source, base=manifest_path.parent))
            else:
                rows = []
    else:
        raise ValueError(f"manifest.{suite} must be an object or list")
    if not isinstance(rows, list):
        raise ValueError(f"manifest.{suite}.cases must be a list")
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"{suite} case {index} is not an object")
        row = dict(raw)
        case_id = _clean(row.get("case_id") or row.get("id") or row.get("name") or f"{suite}_{index}")
        if not case_id or case_id in seen:
            raise ValueError(f"duplicate/empty {suite} case_id: {case_id!r}")
        seen.add(case_id)
        row["case_id"] = case_id
        output.append(row)
    return output


def _load_manifest(path: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ValueError("evaluation manifest must be a JSON object")
    cutoffs = tuple(int(value) for value in payload.get("cutoffs", REQUIRED_CUTOFFS))
    missing = sorted(set(REQUIRED_CUTOFFS) - set(cutoffs))
    if missing:
        raise ValueError(f"manifest cutoffs omit required values: {missing}")
    cases = {suite: _section_cases(payload, suite, path) for suite in ("kis", "qa", "trake")}
    return payload, cases


def _sample_file_sha256(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        if size <= sample_bytes * 3:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        else:
            for offset in (0, max(0, size // 2 - sample_bytes // 2), max(0, size - sample_bytes)):
                handle.seek(offset)
                digest.update(offset.to_bytes(8, "little"))
                digest.update(handle.read(sample_bytes))
    return digest.hexdigest()


def _full_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _full_directory_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    total = 0
    for child in sorted((item for item in path.rglob("*") if item.is_file()), key=lambda p: p.as_posix()):
        rel = child.relative_to(path).as_posix()
        size = child.stat().st_size
        child_hash = _full_file_sha256(child)
        digest.update(f"{rel}\0{size}\0{child_hash}\n".encode("utf-8"))
        count += 1
        total += size
    return {
        "exists": path.exists(),
        "kind": "directory",
        "file_count": count,
        "size_bytes": total,
        "full_content_sha256": digest.hexdigest(),
    }


def _canonical_dataset_identity() -> dict[str, Any]:
    output: dict[str, Any] = {"identity_version": "aic2026-full-content-identity/v1"}
    for name, path in {
        "ocr_source": ROOT / "data" / "ocr" / "ocr.jsonl",
        "asr_source": ROOT / "data" / "asr" / "asr.jsonl",
    }.items():
        if path.exists():
            output[name] = {
                "exists": True,
                "kind": "file",
                "size_bytes": path.stat().st_size,
                "full_content_sha256": _full_file_sha256(path),
            }
        else:
            output[name] = {"exists": False, "kind": "file"}
    mapping = ROOT / "data" / "mapping" / "map-keyframes"
    output["frame_mapping"] = (
        _full_directory_identity(mapping)
        if mapping.exists()
        else {"exists": False, "kind": "directory"}
    )
    return output


def _evaluator_identity() -> dict[str, Any]:
    output: dict[str, Any] = {"contract_version": "aic2026-eval-metrics/v1"}
    for name, path in {
        "runner": Path(__file__).resolve(),
        "core": (ROOT / "scripts" / "aic2026_eval_core.py").resolve(),
    }.items():
        output[name] = {
            "size_bytes": path.stat().st_size,
            "full_sha256": _full_file_sha256(path),
        }
    return output


def _path_signature(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_file():
        stat = path.stat()
        return {
            "path": str(path),
            "exists": True,
            "kind": "file",
            "size_bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "sample_sha256": _sample_file_sha256(path),
        }

    digest = hashlib.sha256()
    count = 0
    total = 0
    latest_mtime = 0.0
    for child in sorted((item for item in path.rglob("*") if item.is_file()), key=lambda p: p.as_posix()):
        stat = child.stat()
        rel = child.relative_to(path).as_posix()
        sample = _sample_file_sha256(child, sample_bytes=64 * 1024)
        digest.update(f"{rel}\0{stat.st_size}\0{sample}\n".encode("utf-8"))
        count += 1
        total += stat.st_size
        latest_mtime = max(latest_mtime, stat.st_mtime)
    return {
        "path": str(path),
        "exists": True,
        "kind": "directory",
        "file_count": count,
        "size_bytes": total,
        "latest_mtime_utc": (
            datetime.fromtimestamp(latest_mtime, timezone.utc).isoformat() if latest_mtime else None
        ),
        "content_signature_sha256": digest.hexdigest(),
    }


def _git_state() -> dict[str, Any]:
    def command(*args: str) -> tuple[int, str]:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, text=True, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        return result.returncode, result.stdout.strip()

    code, commit = command("rev-parse", "HEAD")
    _, branch = command("branch", "--show-current")
    status_code, status = command("status", "--short", "--untracked-files=all")
    return {
        "available": code == 0 and status_code == 0,
        "commit": commit if code == 0 else None,
        "branch": branch or None,
        "dirty": bool(status) if status_code == 0 else None,
        "status_lines": status.splitlines() if status_code == 0 else [],
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest() if status_code == 0 else None,
    }


def _environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("numpy", "torch", "timm", "openai", "pillow", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    cpu_count = os.cpu_count()
    memory_bytes = None
    try:
        import psutil

        memory_bytes = int(psutil.virtual_memory().total)
    except Exception:
        pass

    gpu: dict[str, Any] = {"available": False}
    try:
        import torch

        gpu["available"] = bool(torch.cuda.is_available())
        gpu["torch_cuda"] = getattr(torch.version, "cuda", None)
        if gpu["available"]:
            index = int(torch.cuda.current_device())
            props = torch.cuda.get_device_properties(index)
            gpu.update(
                index=index,
                name=str(props.name),
                total_memory_bytes=int(props.total_memory),
                capability=list(torch.cuda.get_device_capability(index)),
            )
    except Exception as exc:
        gpu["inspection_error"] = f"{type(exc).__name__}: {exc}"

    relevant_env = {}
    for key in (
        "SIGLIP_DEVICE", "SIGLIP_SEARCH_BACKEND", "AIC_QA_MODEL", "AIC_QA_MAX_IMAGES",
        "AIC_QA_VIDEO_K", "TRAKE_OPENAI_MODEL", "TRAKE_OPENAI_REASONING",
        "TRAKE_USE_MULTIMODAL", "TRAKE_USE_OCR", "TRAKE_USE_OBJECT", "TRAKE_USE_ASR",
        "TRAKE_USE_PE",
    ):
        if key in os.environ:
            relevant_env[key] = os.environ[key]
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cpu_logical_count": cpu_count,
        "memory_bytes": memory_bytes,
        "gpu": gpu,
        "packages": packages,
        "relevant_environment": relevant_env,
        "openai_api_key_available": bool(os.getenv("OPENAI_API_KEY")),
    }


def _data_signatures() -> dict[str, Any]:
    targets = {
        "siglip": ROOT / "data" / "index_siglip2",
        "pe_core": ROOT / "data" / "index_pe_core",
        "objects": ROOT / "data" / "index_objects",
        "kis_text": ROOT / "data" / "index_kis_text" / "kis_text.sqlite3",
        "mapping": ROOT / "data" / "mapping" / "map-keyframes",
        "ocr_source": ROOT / "data" / "ocr" / "ocr.jsonl",
        "asr_source": ROOT / "data" / "asr" / "asr.jsonl",
    }
    signatures = {name: _path_signature(path) for name, path in targets.items()}
    signatures["fingerprint_sha256"] = _sha256_json(
        {
            name: {
                key: value
                for key, value in signature.items()
                if key not in {"path", "mtime_utc", "latest_mtime_utc"}
            }
            for name, signature in signatures.items()
        }
    )
    return signatures


def _ocr_completeness(expected_records: int = 177_321) -> dict[str, Any]:
    """Audit OCR source/index identity without opening SQLite for writes."""
    source_path = ROOT / "data" / "ocr" / "ocr.jsonl"
    index_path = ROOT / "data" / "index_kis_text" / "kis_text.sqlite3"
    audit: dict[str, Any] = {
        "expected_ocr_frame_records": int(expected_records),
        "source_path": str(source_path),
        "index_path": str(index_path),
    }
    if not source_path.exists() or not index_path.exists():
        audit.update(
            complete=False,
            blocker="OCR source or text index is missing",
            source_exists=source_path.exists(),
            index_exists=index_path.exists(),
        )
        return audit

    indexed_pairs: set[tuple[str, str]] = set()
    modalities: dict[str, dict[str, int]] = {}
    try:
        uri = index_path.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            connection.execute("PRAGMA query_only=ON")
            for modality, count, unique_rows in connection.execute(
                "SELECT modality, COUNT(*), COUNT(DISTINCT row_index) "
                "FROM records GROUP BY modality ORDER BY modality"
            ):
                modalities[str(modality)] = {
                    "records": int(count),
                    "distinct_siglip_rows": int(unique_rows),
                }
            indexed_pairs = {
                (_video_id(video_id), _keyframe_id(keyframe_id))
                for video_id, keyframe_id in connection.execute(
                    "SELECT video_id, keyframe_id FROM records WHERE modality='ocr'"
                )
            }
            fts_count = int(connection.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0])
            trigram_count = int(connection.execute("SELECT COUNT(*) FROM records_trigram").fetchone()[0])
    except Exception as exc:
        audit.update(complete=False, blocker=f"SQLite audit failed: {type(exc).__name__}: {exc}")
        return audit

    total = valid = parse_errors = has_text = nonempty_text = unique_source = 0
    missing_total = missing_text = 0
    source_pairs: set[tuple[str, str]] = set()
    with source_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except Exception:
                parse_errors += 1
                continue
            if not isinstance(row, dict):
                parse_errors += 1
                continue
            valid += 1
            pair = (_video_id(row.get("video_id")), _keyframe_id(row.get("keyframe_id")))
            if pair[0] and pair[1]:
                source_pairs.add(pair)
            text_bearing = bool(row.get("has_text")) or bool(_clean(row.get("text")))
            has_text += int(bool(row.get("has_text")))
            nonempty_text += int(bool(_clean(row.get("text"))))
            if pair not in indexed_pairs:
                missing_total += 1
                missing_text += int(text_bearing)
    unique_source = len(source_pairs)
    extra_pairs = indexed_pairs - source_pairs
    indexed_ocr = modalities.get("ocr", {}).get("records", 0)
    audit.update(
        source_records=total,
        source_valid_records=valid,
        source_parse_errors=parse_errors,
        source_unique_frames=unique_source,
        source_has_text_records=has_text,
        source_nonempty_text_records=nonempty_text,
        indexed_modalities=modalities,
        indexed_ocr_records=indexed_ocr,
        indexed_unique_ocr_frames=len(indexed_pairs),
        records_fts_rows=fts_count,
        records_trigram_rows=trigram_count,
        missing_source_frames_in_index=missing_total,
        missing_text_bearing_source_frames_in_index=missing_text,
        extra_index_frames= len(extra_pairs),
        source_matches_expected=(total == int(expected_records)),
        all_source_frames_indexed=(missing_total == 0 and len(extra_pairs) == 0),
        all_text_bearing_source_frames_indexed=(missing_text == 0),
        index_coverage_of_all_source_frames=(len(indexed_pairs) / total if total else None),
        index_coverage_of_text_bearing_frames=(indexed_ocr / nonempty_text if nonempty_text else None),
    )
    audit["audit_completed"] = True
    audit["text_bearing_index_complete"] = bool(
        audit["source_matches_expected"]
        and parse_errors == 0
        and audit["all_text_bearing_source_frames_indexed"]
    )
    audit["text_index_contains_all_expected_ocr_frame_records"] = bool(
        audit["source_matches_expected"]
        and parse_errors == 0
        and audit["all_source_frames_indexed"]
    )
    audit["complete"] = audit["text_index_contains_all_expected_ocr_frame_records"]
    audit["interpretation"] = (
        "The text index contains text-bearing OCR frames only; "
        "all-frame completeness is reported separately and is not inferred from model_info.json."
    )
    return audit


def _gold_videos(case: dict[str, Any], *, configured_field: str | None = None) -> list[str]:
    value: Any = None
    for key in (
        configured_field,
        "gold_video_ids",
        "gt_video_ids",
        "gold_video_id",
        "gt_video_id",
        "target_video_id",
        "video_id",
    ):
        if key and case.get(key) not in (None, ""):
            value = case[key]
            break
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    output: list[str] = []
    for item in value:
        video = _video_id(item)
        if video and video not in output:
            output.append(video)
    return output


def _frame_ground_truth(value: Any, *, default_videos: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Normalize manifest frame annotations while preserving original-frame semantics."""
    if value is None:
        return []
    if isinstance(value, dict) and "frames" in value:
        value = value.get("frames")
    if not isinstance(value, list):
        value = [value]
    output: list[dict[str, Any]] = []
    for raw in value:
        if isinstance(raw, dict):
            videos = _gold_videos(raw) or list(default_videos) or [""]
            keyframe = _keyframe_id(
                raw.get("keyframe_id") or raw.get("accepted_keyframe_id") or raw.get("gt_keyframe_id")
            )
            frame = _as_int(
                raw.get("frame_id")
                if raw.get("frame_id") is not None
                else raw.get("original_frame", raw.get("frame_idx"))
            )
            start = _as_int(
                raw.get("frame_start", raw.get("gt_frame_start", raw.get("start_frame")))
            )
            end = _as_int(raw.get("frame_end", raw.get("gt_frame_end", raw.get("end_frame"))))
            if start is not None and end is None:
                end = start
            if end is not None and start is None:
                start = end
            if start is not None and end is not None and start > end:
                start, end = end, start
            for video in videos:
                output.append(
                    {
                        "video_id": _video_id(video),
                        "keyframe_id": keyframe or None,
                        "frame_id": frame,
                        "frame_start": start,
                        "frame_end": end,
                        "timestamp_seconds": _as_float(raw.get("timestamp_seconds")),
                    }
                )
        else:
            frame = _as_int(raw)
            if frame is not None:
                for video in list(default_videos) or [""]:
                    output.append(
                        {
                            "video_id": _video_id(video),
                            "keyframe_id": None,
                            "frame_id": frame,
                            "frame_start": None,
                            "frame_end": None,
                            "timestamp_seconds": None,
                        }
                    )
    return output


def _legacy_frame_ground_truth(case: dict[str, Any], videos: Sequence[str]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for key in ("evidence_ground_truth", "frame_ground_truth"):
        if case.get(key) is not None:
            frames.extend(_frame_ground_truth(case[key], default_videos=videos))
    raw_ids = (
        case.get("gt_frame_ids")
        or case.get("accepted_frame_ids")
        or case.get("evidence_frame_ids")
        or []
    )
    if not isinstance(raw_ids, list):
        raw_ids = [raw_ids]
    keyframes = case.get("accepted_keyframe_ids") or case.get("gt_keyframe_ids") or []
    if not isinstance(keyframes, list):
        keyframes = [keyframes]
    start = _as_int(case.get("gt_frame_start", case.get("frame_start")))
    end = _as_int(case.get("gt_frame_end", case.get("frame_end")))
    for video in list(videos) or [""]:
        for value in raw_ids:
            frame = _as_int(value)
            if frame is not None:
                frames.append({"video_id": video, "keyframe_id": None, "frame_id": frame, "frame_start": None, "frame_end": None, "timestamp_seconds": None})
        for value in keyframes:
            kid = _keyframe_id(value)
            if kid:
                frames.append({"video_id": video, "keyframe_id": kid, "frame_id": None, "frame_start": None, "frame_end": None, "timestamp_seconds": None})
        if start is not None or end is not None:
            lo = start if start is not None else end
            hi = end if end is not None else start
            assert lo is not None and hi is not None
            if lo > hi:
                lo, hi = hi, lo
            frames.append({"video_id": video, "keyframe_id": None, "frame_id": None, "frame_start": lo, "frame_end": hi, "timestamp_seconds": None})
    # Stable de-duplication.
    dedup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for frame in frames:
        key = tuple(frame.get(name) for name in ("video_id", "keyframe_id", "frame_id", "frame_start", "frame_end"))
        dedup[key] = frame
    return list(dedup.values())


def _frame_matches(row: dict[str, Any], ground_truth: Sequence[dict[str, Any]]) -> bool:
    video = _video_id(row.get("video_id"))
    keyframe = _keyframe_id(row.get("keyframe_id"))
    # Only explicit original-frame fields are accepted.  keyframe_id is never
    # coerced to an original video frame number.
    frame = None
    for key in ("frame_id", "original_frame", "frame_idx", "frame_index"):
        frame = _as_int(row.get(key))
        if frame is not None:
            break
    for expected in ground_truth:
        expected_video = _video_id(expected.get("video_id"))
        if expected_video and video != expected_video:
            continue
        expected_keyframe = _keyframe_id(expected.get("keyframe_id"))
        if expected_keyframe and keyframe == expected_keyframe:
            return True
        expected_frame = _as_int(expected.get("frame_id"))
        if expected_frame is not None and frame == expected_frame:
            return True
        start = _as_int(expected.get("frame_start"))
        end = _as_int(expected.get("frame_end"))
        if frame is not None and start is not None and end is not None and start <= frame <= end:
            return True
    return False


def _first_video_rank(rows: Sequence[dict[str, Any]], gold: Sequence[str]) -> int | None:
    targets = {_video_id(value) for value in gold}
    for rank, row in enumerate(rows, start=1):
        if _video_id(row.get("video_id")) in targets:
            return rank
    return None


def _unique_video_rank(rows: Sequence[dict[str, Any]], gold: Sequence[str]) -> int | None:
    targets = {_video_id(value) for value in gold}
    seen: set[str] = set()
    rank = 0
    for row in rows:
        video = _video_id(row.get("video_id"))
        if not video or video in seen:
            continue
        seen.add(video)
        rank += 1
        if video in targets:
            return rank
    return None


def _first_frame_rank(rows: Sequence[dict[str, Any]], ground_truth: Sequence[dict[str, Any]]) -> int | None:
    for rank, row in enumerate(rows, start=1):
        if _frame_matches(row, ground_truth):
            return rank
    return None


def _normalize_answer(value: Any) -> str:
    text = unicodedata.normalize("NFKD", _clean(value).casefold()).replace("đ", "d")
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


def _token_f1(prediction: str, gold: str) -> float:
    predicted = _normalize_answer(prediction).split()
    expected = _normalize_answer(gold).split()
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    predicted_counts: defaultdict[str, int] = defaultdict(int)
    expected_counts: defaultdict[str, int] = defaultdict(int)
    for token in predicted:
        predicted_counts[token] += 1
    for token in expected:
        expected_counts[token] += 1
    overlap = sum(min(count, expected_counts[token]) for token, count in predicted_counts.items())
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)


def _answer_scores(answer: Any, ground_truth: Any) -> dict[str, Any]:
    block = ground_truth if isinstance(ground_truth, dict) else {}
    aliases = [str(value) for value in block.get("aliases", []) if _clean(value)]
    if not aliases and ground_truth and not isinstance(ground_truth, dict):
        aliases = [str(ground_truth)]
    normalized = _normalize_answer(answer)
    exact = int(bool(aliases) and normalized in {_normalize_answer(alias) for alias in aliases})
    f1 = max((_token_f1(str(answer), alias) for alias in aliases), default=0.0)
    concepts = block.get("required_concepts") or []
    concept_hits: list[dict[str, Any]] = []
    for index, concept in enumerate(concepts, start=1):
        if isinstance(concept, dict):
            concept_aliases = concept.get("aliases") or []
            concept_id = _clean(concept.get("concept_id") or f"concept_{index}")
        else:
            concept_aliases = [concept]
            concept_id = f"concept_{index}"
        hit = False
        for alias in concept_aliases:
            phrase = _normalize_answer(alias)
            if phrase and f" {phrase} " in f" {normalized} ":
                hit = True
                break
        concept_hits.append({"concept_id": concept_id, "hit": hit})
    concept_recall = (
        sum(int(item["hit"]) for item in concept_hits) / len(concept_hits)
        if concept_hits
        else float(exact)
    )
    threshold = _as_float(block.get("semantic_min_concept_recall"))
    if threshold is None:
        threshold = 1.0
    semantic = int(bool(aliases or concepts) and (concept_recall >= threshold or exact == 1))
    return {
        "normalized_prediction": normalized,
        "exact_match": exact,
        "token_f1": f1,
        "concept_recall": concept_recall,
        "semantic_correct": semantic,
        "concept_hits": concept_hits,
    }


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    clean_values = sorted(value for value in values if math.isfinite(value))
    if not clean_values:
        return None
    if len(clean_values) == 1:
        return clean_values[0]
    position = (len(clean_values) - 1) * quantile
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return clean_values[lo]
    return clean_values[lo] * (hi - position) + clean_values[hi] * (position - lo)


def _latency_stats(values: Iterable[Any]) -> dict[str, Any]:
    numbers = [number for value in values if (number := _as_float(value)) is not None and number >= 0]
    return {
        "count": len(numbers),
        "min": min(numbers) if numbers else None,
        "mean": statistics.fmean(numbers) if numbers else None,
        "p50": _percentile(numbers, 0.50),
        "p95": _percentile(numbers, 0.95),
        "max": max(numbers) if numbers else None,
        "samples_seconds": numbers,
    }


def _aggregate_timing_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for sample in samples:
        suite = _clean(sample.get("suite"))
        timing = sample.get("timing_seconds") or {}
        for stage, raw in timing.items():
            value = _as_float(raw)
            if suite and value is not None and value >= 0:
                grouped[f"{suite}.{stage}"].append(value)
    return {name: _latency_stats(values) for name, values in sorted(grouped.items())}


def _metric(
    name: str,
    values: Sequence[float | int | None],
    *,
    protected: bool = True,
    kind: str = "quality",
    discrete_hits: bool = False,
) -> dict[str, Any]:
    numbers = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    binary = bool(discrete_hits and numbers) and all(value in {0.0, 1.0} for value in numbers)
    value = statistics.fmean(numbers) if numbers else None
    if eval_core is not None and kind == "quality":
        record = eval_core.quality_metric(
            value,
            hit_count=(int(sum(numbers)) if binary else None),
            denominator=len(numbers),
            protected=bool(protected and numbers),
        )
    else:
        record = {
            "value": value,
            "kind": kind,
            "direction": "higher",
            "protected": bool(protected and numbers),
            "denominator": len(numbers),
        }
        if binary:
            record["hit_count"] = int(sum(numbers))
    record["sample_sum"] = sum(numbers) if numbers else None
    return record


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _compact_result(row: dict[str, Any], *, mapping: Any = None) -> dict[str, Any]:
    item = dict(row)
    if mapping is not None:
        try:
            item = mapping.enrich(item)
        except Exception:
            pass
    output: dict[str, Any] = {}
    for key in (
        "rank", "video_id", "keyframe_id", "frame_id", "timestamp_seconds", "fps", "index",
        "score", "cosine_score", "semantic_score", "fusion_score", "final_score", "pe_score",
        "object_score", "result_source", "fusion_modalities", "candidate_rank",
        "candidate_coverage", "candidate_coverage_ratio", "candidate_aggregate_score",
        "dante_score", "dante_score_mean", "dante_rank_before_vlm", "vlm_score", "vlm_phase",
    ):
        if key in item:
            output[key] = _json_safe(item[key])
    output["video_id"] = _video_id(item.get("video_id"))
    output["keyframe_id"] = _keyframe_id(item.get("keyframe_id"))
    # Explicitly retain mapping validity; a missing original frame stays null.
    output["frame_id"] = _as_int(item.get("frame_id"))
    output["frame_mapping_valid"] = bool(item.get("frame_mapping_valid", output["frame_id"] is not None))
    if isinstance(item.get("sequence"), list):
        output["sequence"] = [
            _compact_sequence_frame(frame, video_id=output["video_id"], mapping=mapping)
            for frame in item["sequence"]
            if isinstance(frame, dict)
        ]
    return output


def _compact_sequence_frame(frame: dict[str, Any], *, video_id: str, mapping: Any) -> dict[str, Any]:
    item = dict(frame)
    item.setdefault("video_id", video_id)
    if mapping is not None:
        try:
            item = mapping.enrich(item)
        except Exception:
            pass
    output = {
        key: _json_safe(item.get(key))
        for key in (
            "event_id", "video_id", "keyframe_id", "frame_id", "timestamp_seconds", "index",
            "local_position", "semantic_score", "event_score", "multimodal_bonus",
        )
        if key in item
    }
    output["video_id"] = _video_id(item.get("video_id") or video_id)
    output["keyframe_id"] = _keyframe_id(item.get("keyframe_id"))
    output["frame_id"] = _as_int(item.get("frame_id"))
    output["frame_mapping_valid"] = bool(item.get("frame_mapping_valid", output["frame_id"] is not None))
    alternatives = item.get("alternatives")
    if isinstance(alternatives, list):
        output["alternatives"] = []
        for alternative in alternatives:
            if not isinstance(alternative, dict):
                continue
            candidate = dict(alternative)
            candidate.setdefault("video_id", video_id)
            if mapping is not None:
                try:
                    candidate = mapping.enrich(candidate)
                except Exception:
                    pass
            output["alternatives"].append(
                {
                    "video_id": _video_id(candidate.get("video_id")),
                    "keyframe_id": _keyframe_id(candidate.get("keyframe_id")),
                    "frame_id": _as_int(candidate.get("frame_id")),
                    "timestamp_seconds": _as_float(candidate.get("timestamp_seconds")),
                    "index": _as_int(candidate.get("index")),
                    "event_score": _as_float(candidate.get("event_score")),
                    "semantic_score": _as_float(candidate.get("semantic_score")),
                    "is_selected": bool(candidate.get("is_selected")),
                }
            )
    return output


def _image_resolver(kis: Any):
    def resolve(video_id: str, keyframe_id: str) -> Path | None:
        try:
            index = kis.mapping.metadata_index(video_id, keyframe_id)
        except Exception:
            index = None
        if index is None:
            return None
        try:
            raw = kis.siglip.metadata[int(index)].get("keyframe_path")
        except Exception:
            return None
        if not raw:
            return None
        path = Path(str(raw))
        return path if path.is_absolute() else (ROOT / path).resolve()

    return resolve


class Runtime:
    def __init__(
        self,
        *,
        suites: set[str],
        profile: str,
        top_depth: int,
        trake_final_depth: int,
    ) -> None:
        from src.retrieval import RetrievalEngine
        from src.retrieval.config import RetrievalConfig

        self.initialization_seconds: dict[str, float] = {}
        started = time.perf_counter()
        retrieval_config = RetrievalConfig(project_root=ROOT)
        retrieval_config.final_top_k = max(int(retrieval_config.final_top_k), int(top_depth))
        self.engine = RetrievalEngine(retrieval_config)
        self.initialization_seconds["retrieval_engine"] = time.perf_counter() - started

        self.kis = None
        self.qa = None
        self.trake = None
        self.mapping = None

        if suites & {"kis", "qa"}:
            from src.tasks.kis import KISConfig, KISPipeline

            started = time.perf_counter()
            kis_config = KISConfig.for_profile(profile)
            kis_config.branch_top_k = max(int(kis_config.branch_top_k), int(top_depth))
            kis_config.candidate_pool = max(int(kis_config.candidate_pool), int(top_depth))
            kis_config.final_top_k = max(int(kis_config.final_top_k), int(top_depth))
            # Evaluation must not add/replace entries in the live persistent cache.
            kis_config.translation_cache_enabled = False
            self.kis = KISPipeline(config=kis_config, retrieval_engine=self.engine)
            self.mapping = self.kis.mapping
            self.initialization_seconds["kis"] = time.perf_counter() - started

        if "qa" in suites:
            from src.tasks.qa import QAPipeline

            started = time.perf_counter()
            assert self.kis is not None
            self.qa = QAPipeline(self.kis)
            self.initialization_seconds["qa"] = time.perf_counter() - started

        if "trake" in suites:
            from src.tasks.trake.config import TrakeConfig
            from src.tasks.trake.pipeline import TrakePipeline

            started = time.perf_counter()
            config = TrakeConfig.from_env()
            config.candidate_video_k = max(100, int(config.candidate_video_k), int(trake_final_depth))
            config.final_video_k = max(100, int(config.final_video_k), int(trake_final_depth))
            self.trake = TrakePipeline(retrieval_engine=self.engine, config=config)
            self.initialization_seconds["trake"] = time.perf_counter() - started

        if self.mapping is None:
            from src.tasks.kis.metadata import FrameMappingResolver

            started = time.perf_counter()
            self.mapping = FrameMappingResolver(
                ROOT,
                self.engine.siglip.metadata,
                mapping_dir="data/mapping/map-keyframes",
                media_info_dir="data/metadata/media-info",
                preload_mapping=True,
            )
            self.initialization_seconds["frame_mapping"] = time.perf_counter() - started

        self.initialization_seconds["total"] = sum(
            value for key, value in self.initialization_seconds.items() if key != "total"
        )

    def status(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "initialization_seconds": self.initialization_seconds,
            "retrieval": {
                "siglip": self.engine.siglip.status(),
                "config": {
                    "branch_top_k": self.engine.config.branch_top_k,
                    "final_top_k": self.engine.config.final_top_k,
                    "siglip_device": self.engine.config.siglip_device,
                    "siglip_search_backend": self.engine.config.siglip_search_backend,
                },
            },
        }
        if self.kis is not None:
            result["kis"] = self.kis.status()
            result["kis"]["translation_cache_enabled"] = bool(self.kis.config.translation_cache_enabled)
        if self.qa is not None:
            result["qa"] = {
                "model": self.qa.model,
                "max_images": self.qa.max_images,
                "max_candidate_videos": self.qa.max_candidate_videos,
            }
        if self.trake is not None:
            result["trake"] = {
                "candidate_video_k": self.trake.config.candidate_video_k,
                "final_video_k": self.trake.config.final_video_k,
                "use_vlm_reranker": self.trake.config.use_vlm_reranker,
                "decomposer_model": self.trake.decomposer.model_id,
            }
        return _json_safe(result)


def _query_for_kis(case: dict[str, Any], section: dict[str, Any], override: str | None) -> str:
    field = override or _clean(section.get("query_field")) or "query"
    for key in (field, "query", "query_en", "query_vi"):
        query = _clean(case.get(key))
        if query:
            return query
    raise ValueError(f"KIS case {case['case_id']} has no usable query")


def _warmup_items(manifest: dict[str, Any], suite: str) -> list[dict[str, Any]]:
    raw = (manifest.get("warmups") or {}).get(suite, [])
    if isinstance(raw, (str, dict)):
        raw = [raw]
    output = []
    for item in raw or []:
        output.append({"query": item} if isinstance(item, str) else dict(item))
    return output


def _run_warmups(
    runtime: Runtime,
    manifest: dict[str, Any],
    *,
    suites: set[str],
    warmup_runs: int,
    top_depth: int,
    kis_depth: int,
    kis_search_mode: str,
    qa_search_mode: str,
    trake_mode: str,
    qa_answer: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    for suite in ("kis", "qa", "trake"):
        if suite not in suites:
            continue
        items = _warmup_items(manifest, suite)
        for repeat in range(1, warmup_runs + 1):
            for index, item in enumerate(items, start=1):
                started = time.perf_counter()
                row: dict[str, Any] = {"suite": suite, "repeat": repeat, "warmup_index": index, "error": None}
                native: dict[str, Any] = {}
                try:
                    if suite == "kis":
                        assert runtime.kis is not None
                        payload = runtime.kis.search(
                            _clean(item.get("query")), top_k=kis_depth, result_source="fusion",
                            search_mode=kis_search_mode, include_debug_rankings=False, use_result_cache=False,
                        )
                        native = dict(payload.get("timing_seconds") or {})
                    elif suite == "qa":
                        assert runtime.qa is not None
                        # collect_evidence does not expose KIS's use_result_cache
                        # flag.  Clear only the process-local result cache so a
                        # repeated eval remains a real warm query, not a 0 ms hit.
                        if runtime.kis is not None:
                            runtime.kis._result_cache.clear()
                        payload = runtime.qa.collect_evidence(
                            _clean(item.get("event_description") or item.get("query")),
                            _clean(item.get("question") or item.get("query")),
                            top_k=top_depth,
                            search_mode=qa_search_mode,
                            text_top_k=20,
                        )
                        native = dict(payload.get("timing_seconds") or {})
                        if qa_answer and bool(item.get("run_answer")):
                            api_started = time.perf_counter()
                            runtime.qa.answer(
                                _clean(item.get("event_description") or item.get("query")),
                                _clean(item.get("question") or item.get("query")),
                                candidates=list(payload.get("results") or []),
                                text_evidence=list(payload.get("text_evidence") or []),
                                image_resolver=_image_resolver(runtime.kis),
                            )
                            native["answer_api"] = time.perf_counter() - api_started
                    else:
                        assert runtime.trake is not None
                        payload = runtime.trake.run(_clean(item.get("query")), mode=trake_mode)
                        native = dict(payload.get("timing_seconds") or {})
                except Exception as exc:
                    row["error"] = _error_text(exc)
                native["wall"] = time.perf_counter() - started
                row["timing_seconds"] = native
                rows.append(row)
                timings.append({"suite": suite, "timing_seconds": native})
                print(f"[warmup] {suite} {repeat}/{warmup_runs} #{index}: " + (row["error"] or f"{native['wall']:.3f}s"), flush=True)
    return rows, timings


def _run_kis_cases(
    runtime: Runtime,
    cases: Sequence[dict[str, Any]],
    section: dict[str, Any],
    *,
    repeats: int,
    top_depth: int,
    search_mode: str,
    query_field: str | None,
    fail_fast: bool,
) -> list[dict[str, Any]]:
    assert runtime.kis is not None
    gold_field = _clean(section.get("gold_video_field")) or None
    diagnostic_ids = {_clean(value) for value in section.get("diagnostic_only_case_ids", [])}
    rows: list[dict[str, Any]] = []
    total = len(cases) * repeats
    current = 0
    for repeat in range(1, repeats + 1):
        for case in cases:
            current += 1
            case_id = case["case_id"]
            gold = _gold_videos(case, configured_field=gold_field)
            row: dict[str, Any] = {
                "suite": "kis",
                "case_id": case_id,
                "repeat": repeat,
                "gold_video_ids": gold,
                "diagnostic_only": case_id in diagnostic_ids or bool(case.get("expected_ambiguous")),
                "error": None,
            }
            started = time.perf_counter()
            native: dict[str, Any] = {}
            try:
                if not gold:
                    raise ValueError("case has no gold video")
                query = _query_for_kis(case, section, query_field)
                row["query"] = query
                payload = runtime.kis.search(
                    query,
                    top_k=top_depth,
                    result_source="fusion",
                    search_mode=search_mode,
                    include_debug_rankings=False,
                    use_result_cache=False,
                )
                native = dict(payload.get("timing_seconds") or {})
                predictions = [
                    _compact_result(item, mapping=runtime.mapping)
                    for item in list(payload.get("results") or [])[:top_depth]
                    if isinstance(item, dict)
                ]
                frame_gt = _legacy_frame_ground_truth(case, gold)
                row.update(
                    predictions=predictions,
                    requested_depth=top_depth,
                    result_count=len(predictions),
                    unique_video_count=len(
                        {_video_id(item.get("video_id")) for item in predictions if _video_id(item.get("video_id"))}
                    ),
                    video_rank=_first_video_rank(predictions, gold),
                    unique_video_rank=_unique_video_rank(predictions, gold),
                    frame_ground_truth=frame_gt,
                    evidence_frame_rank=_first_frame_rank(predictions, frame_gt) if frame_gt else None,
                    query_route=_json_safe(payload.get("query_route") or {}),
                    diagnostics=_json_safe(payload.get("diagnostics") or {}),
                )
            except Exception as exc:
                row["error"] = _error_text(exc)
                row.setdefault("predictions", [])
                row.setdefault("requested_depth", top_depth)
                row.setdefault("result_count", 0)
                row.setdefault("unique_video_count", 0)
                row.setdefault("video_rank", None)
                row.setdefault("unique_video_rank", None)
                row.setdefault("frame_ground_truth", _legacy_frame_ground_truth(case, gold))
                row.setdefault("evidence_frame_rank", None)
                if fail_fast:
                    raise
            native["wall"] = time.perf_counter() - started
            row["timing_seconds"] = native
            rows.append(row)
            rank = row.get("unique_video_rank")
            print(
                f"[KIS {current}/{total}] {case_id}: "
                + (row["error"] or f"video_rank={rank if rank is not None else 'MISS'} wall={native['wall']:.3f}s"),
                flush=True,
            )
    return rows


def _run_qa_cases(
    runtime: Runtime,
    cases: Sequence[dict[str, Any]],
    *,
    repeats: int,
    top_depth: int,
    text_top_k: int,
    search_mode: str,
    run_answers: bool,
    fail_fast: bool,
) -> list[dict[str, Any]]:
    assert runtime.qa is not None and runtime.kis is not None
    rows: list[dict[str, Any]] = []
    resolver = _image_resolver(runtime.kis)
    total = len(cases) * repeats
    current = 0
    for repeat in range(1, repeats + 1):
        for case in cases:
            current += 1
            case_id = case["case_id"]
            event = _clean(case.get("event_description") or case.get("event") or case.get("query"))
            question = _clean(case.get("question"))
            gold = _gold_videos(case)
            frame_gt = _frame_ground_truth(case.get("evidence_ground_truth"), default_videos=gold)
            row: dict[str, Any] = {
                "suite": "qa",
                "case_id": case_id,
                "repeat": repeat,
                "event_description": event,
                "question": question,
                "gold_video_ids": gold,
                "evidence_ground_truth": frame_gt,
                "answer_requested": run_answers,
                "error": None,
                "answer_error": None,
            }
            started = time.perf_counter()
            native: dict[str, Any] = {}
            try:
                if not event or not question or not gold:
                    raise ValueError("QA case requires event_description, question, and gold_video_ids")
                runtime.kis._result_cache.clear()
                evidence = runtime.qa.collect_evidence(
                    event,
                    question,
                    top_k=top_depth,
                    search_mode=search_mode,
                    text_top_k=text_top_k,
                )
                native = dict(evidence.get("timing_seconds") or {})
                predictions = [
                    _compact_result(item, mapping=runtime.mapping)
                    for item in list(evidence.get("results") or [])[:top_depth]
                    if isinstance(item, dict)
                ]
                candidate_videos = [
                    {
                        "rank": index,
                        "video_id": _video_id(item.get("video_id")),
                        "video_rank": _as_int(item.get("video_rank")) or index,
                        "first_rank": _as_int(item.get("first_rank")),
                        "hits": _as_int(item.get("hits")),
                        "rrf": _as_float(item.get("rrf")),
                    }
                    for index, item in enumerate(evidence.get("candidate_videos") or [], start=1)
                    if isinstance(item, dict)
                ]
                text_evidence = []
                for index, item in enumerate(evidence.get("text_evidence") or [], start=1):
                    if not isinstance(item, dict):
                        continue
                    mapped = runtime.mapping.enrich(item)
                    text_evidence.append(
                        {
                            "rank": index,
                            "modality": _clean(mapped.get("modality")),
                            "query_source": _clean(mapped.get("query_source")),
                            "video_id": _video_id(mapped.get("video_id")),
                            "keyframe_id": _keyframe_id(mapped.get("keyframe_id")),
                            "frame_id": _as_int(mapped.get("frame_id")),
                            "timestamp_seconds": _as_float(mapped.get("timestamp_seconds")),
                            "text": _clean(mapped.get("text")),
                        }
                    )
                row.update(
                    predictions=predictions,
                    candidate_videos=candidate_videos,
                    requested_visual_depth=top_depth,
                    candidate_video_depth_limit=int(runtime.qa.max_candidate_videos),
                    visual_result_count=len(predictions),
                    text_evidence=text_evidence,
                    video_rank=_first_video_rank(candidate_videos, gold),
                    visual_video_rank=_first_video_rank(predictions, gold),
                    evidence_frame_rank=_first_frame_rank(predictions, frame_gt) if frame_gt else None,
                    diagnostics=_json_safe(evidence.get("diagnostics") or {}),
                )

                if run_answers:
                    api_started = time.perf_counter()
                    try:
                        answer = runtime.qa.answer(
                            event,
                            question,
                            candidates=list(evidence.get("results") or []),
                            text_evidence=list(evidence.get("text_evidence") or []),
                            image_resolver=resolver,
                        )
                        native["answer_api"] = time.perf_counter() - api_started
                        prediction = _clean(answer.get("answer"))
                        answer_gt = case.get("answer_ground_truth") or {}
                        aliases = list(answer_gt.get("aliases") or [])
                        concepts = list(answer_gt.get("required_concepts") or [])
                        threshold = _as_float(answer_gt.get("semantic_min_concept_recall")) or 1.0
                        if eval_core is not None:
                            scores = eval_core.answer_scores(
                                prediction, aliases, concepts, semantic_threshold=threshold
                            )
                        else:
                            scores = _answer_scores(prediction, answer_gt)
                        submission = answer.get("submission")
                        mapped_submission = None
                        if isinstance(submission, dict):
                            mapped_submission = runtime.mapping.enrich(submission)
                        selected_correct = (
                            int(_frame_matches(mapped_submission, frame_gt))
                            if mapped_submission is not None and frame_gt
                            else 0
                        )
                        row.update(
                            answer={
                                "prediction": prediction,
                                "confidence": _as_float(answer.get("confidence")),
                                "best_image_id": answer.get("best_image_id"),
                                "evidence": _json_safe(answer.get("evidence") or []),
                                "justification": _clean(answer.get("justification")),
                                "model": answer.get("model"),
                                "submission": _json_safe(mapped_submission),
                            },
                            answer_scores=_json_safe(scores),
                            selected_evidence_frame_correct=selected_correct,
                        )
                    except Exception as exc:
                        native["answer_api"] = time.perf_counter() - api_started
                        row["answer_error"] = _error_text(exc)
                        row["answer"] = None
                        row["answer_scores"] = None
                        row["selected_evidence_frame_correct"] = 0
                        if fail_fast:
                            raise
                else:
                    row.update(answer=None, answer_scores=None, selected_evidence_frame_correct=None)
            except Exception as exc:
                row["error"] = _error_text(exc)
                row.setdefault("predictions", [])
                row.setdefault("candidate_videos", [])
                row.setdefault("requested_visual_depth", top_depth)
                row.setdefault("candidate_video_depth_limit", int(runtime.qa.max_candidate_videos))
                row.setdefault("visual_result_count", 0)
                row.setdefault("text_evidence", [])
                row.setdefault("video_rank", None)
                row.setdefault("visual_video_rank", None)
                row.setdefault("evidence_frame_rank", None)
                row.setdefault("answer", None)
                row.setdefault("answer_scores", None)
                row.setdefault("selected_evidence_frame_correct", 0 if run_answers else None)
                if fail_fast:
                    raise
            native["total_with_answer" if run_answers else "wall"] = time.perf_counter() - started
            row["timing_seconds"] = native
            rows.append(row)
            print(
                f"[QA {current}/{total}] {case_id}: "
                + (
                    row["error"]
                    or f"video_rank={row.get('video_rank') or 'MISS'} evidence_rank={row.get('evidence_frame_rank') or 'MISS'} "
                    f"answer={((row.get('answer') or {}).get('prediction') if run_answers else 'SKIPPED')}"
                ),
                flush=True,
            )
    return rows


def _rank_hit(rank: Any, cutoff: int) -> int:
    value = _as_int(rank)
    return int(value is not None and value <= cutoff)


def _recall_values(
    rows: Sequence[dict[str, Any]],
    *,
    rank_key: str,
    cutoff: int,
    available_depth_key: str | None = None,
) -> list[int]:
    if available_depth_key and any(
        not row.get("error")
        and _as_int(row.get(rank_key)) is None
        and int(_as_int(row.get(available_depth_key)) or 0) < cutoff
        for row in rows
    ):
        # A successful but deliberately truncated ranking cannot turn an
        # unseen target into a measured miss at a deeper cutoff.
        return []
    return [_rank_hit(row.get(rank_key), cutoff) for row in rows]


def _aggregate_metrics(
    kis_rows: Sequence[dict[str, Any]],
    qa_rows: Sequence[dict[str, Any]],
    trake_rows: Sequence[dict[str, Any]],
    *,
    qa_answers_enabled: bool,
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}

    kis_quality = [row for row in kis_rows if not row.get("diagnostic_only")]
    for cutoff in REQUIRED_CUTOFFS:
        metrics[f"kis.video_recall@{cutoff}"] = _metric(
            f"kis.video_recall@{cutoff}",
            _recall_values(
                kis_quality,
                rank_key="unique_video_rank",
                cutoff=cutoff,
                available_depth_key="unique_video_count",
            ),
            discrete_hits=True,
        )
        metrics[f"kis.frame_recall@{cutoff}"] = _metric(
            f"kis.frame_recall@{cutoff}",
            _recall_values(
                [row for row in kis_quality if row.get("frame_ground_truth")],
                rank_key="evidence_frame_rank",
                cutoff=cutoff,
                available_depth_key="result_count",
            ),
            discrete_hits=True,
        )
    metrics["kis.reciprocal_video_rank"] = _metric(
        "kis.reciprocal_video_rank",
        [
            0.0 if _as_int(row.get("unique_video_rank")) is None else 1.0 / int(row["unique_video_rank"])
            for row in kis_quality
        ],
    )

    for cutoff in REQUIRED_CUTOFFS:
        metrics[f"qa.video_recall@{cutoff}"] = _metric(
            f"qa.video_recall@{cutoff}",
            _recall_values(
                qa_rows,
                rank_key="video_rank",
                cutoff=cutoff,
                available_depth_key="candidate_video_depth_limit",
            ),
            discrete_hits=True,
        )
        metrics[f"qa.evidence_frame_recall@{cutoff}"] = _metric(
            f"qa.evidence_frame_recall@{cutoff}",
            _recall_values(
                [row for row in qa_rows if row.get("evidence_ground_truth")],
                rank_key="evidence_frame_rank",
                cutoff=cutoff,
                available_depth_key="visual_result_count",
            ),
            discrete_hits=True,
        )
    exact_values: list[int] = []
    semantic_values: list[int] = []
    token_values: list[float] = []
    concept_values: list[float] = []
    selected_values: list[int] = []
    if qa_answers_enabled:
        for row in qa_rows:
            scores = row.get("answer_scores") or {}
            exact_values.append(int(bool(scores.get("exact_correct", scores.get("exact_match", False)))))
            semantic_values.append(int(bool(scores.get("semantic_correct", False))))
            token_values.append(float(_as_float(scores.get("token_f1")) or 0.0))
            concepts = scores.get("concepts") or {}
            coverage = _as_float(concepts.get("coverage"))
            if coverage is None:
                coverage = _as_float(scores.get("concept_recall"))
            concept_values.append(float(coverage or 0.0))
            selected_values.append(int(bool(row.get("selected_evidence_frame_correct"))))
    metrics["qa.answer_exact_accuracy"] = _metric(
        "qa.answer_exact_accuracy", exact_values, protected=qa_answers_enabled, discrete_hits=True
    )
    metrics["qa.answer_semantic_accuracy"] = _metric(
        "qa.answer_semantic_accuracy", semantic_values, protected=qa_answers_enabled, discrete_hits=True
    )
    metrics["qa.answer_token_f1"] = _metric(
        "qa.answer_token_f1", token_values, protected=qa_answers_enabled
    )
    metrics["qa.answer_concept_recall"] = _metric(
        "qa.answer_concept_recall", concept_values, protected=qa_answers_enabled
    )
    metrics["qa.selected_evidence_frame_accuracy"] = _metric(
        "qa.selected_evidence_frame_accuracy", selected_values, protected=qa_answers_enabled, discrete_hits=True
    )

    for cutoff in REQUIRED_CUTOFFS:
        metrics[f"trake.video_recall@{cutoff}"] = _metric(
            f"trake.video_recall@{cutoff}",
            _recall_values(
                trake_rows,
                rank_key="unique_video_rank",
                cutoff=cutoff,
                available_depth_key="unique_video_count",
            ),
            discrete_hits=True,
        )
        event_values: list[int] = []
        sequence_values: list[int] = []
        unknown_depth = any(
            not row.get("error")
            and _as_int(row.get("unique_video_rank")) is None
            and int(_as_int(row.get("unique_video_count")) or 0) < cutoff
            for row in trake_rows
            if row.get("event_ground_truth")
        )
        if unknown_depth:
            metrics[f"trake.event_frame_recall@{cutoff}"] = _metric(
                f"trake.event_frame_recall@{cutoff}", [], discrete_hits=True
            )
            metrics[f"trake.sequence_frame_recall@{cutoff}"] = _metric(
                f"trake.sequence_frame_recall@{cutoff}", [], discrete_hits=True
            )
            continue
        for row in trake_rows:
            annotated = list(row.get("event_ground_truth") or [])
            if not annotated:
                continue
            rank_hit = _rank_hit(row.get("unique_video_rank"), cutoff)
            details = (row.get("target_sequence_score") or {}).get("details") or []
            by_event = {
                _clean(item.get("event_id")): bool(item.get("correct"))
                for item in details
                if isinstance(item, dict)
            }
            hits = [
                int(bool(rank_hit) and by_event.get(_clean(event.get("event_id")), False))
                for event in annotated
            ]
            event_values.extend(hits)
            score = row.get("target_sequence_score") or {}
            ordered = (
                bool(score.get("event_order_correct"))
                and row.get("original_frame_order_correct") is True
            )
            sequence_values.append(int(bool(hits) and all(hits) and ordered))
        metrics[f"trake.event_frame_recall@{cutoff}"] = _metric(
            f"trake.event_frame_recall@{cutoff}", event_values, discrete_hits=True
        )
        metrics[f"trake.sequence_frame_recall@{cutoff}"] = _metric(
            f"trake.sequence_frame_recall@{cutoff}", sequence_values, discrete_hits=True
        )

    annotated_event_values: list[int] = []
    exact_sequence_values: list[int] = []
    coherent_sequence_values: list[int] = []
    for row in trake_rows:
        annotated = list(row.get("event_ground_truth") or [])
        if not annotated:
            continue
        score = row.get("target_sequence_score") or {}
        details = score.get("details") or []
        by_event = {
            _clean(item.get("event_id")): bool(item.get("correct"))
            for item in details
            if isinstance(item, dict)
        }
        hits = [int(by_event.get(_clean(event.get("event_id")), False)) for event in annotated]
        annotated_event_values.extend(hits)
        ordered = (
            bool(score.get("event_order_correct"))
            and row.get("original_frame_order_correct") is True
        )
        exact = int(bool(hits) and all(hits) and ordered)
        exact_sequence_values.append(exact)
        coherent_sequence_values.append(exact)
    metrics["trake.event_frame_accuracy"] = _metric(
        "trake.event_frame_accuracy", annotated_event_values, discrete_hits=True
    )
    metrics["trake.sequence_frame_accuracy"] = _metric(
        "trake.sequence_frame_accuracy", exact_sequence_values, discrete_hits=True
    )
    metrics["trake.coherent_sequence_accuracy"] = _metric(
        "trake.coherent_sequence_accuracy", coherent_sequence_values, discrete_hits=True
    )
    metrics["trake.event_count_accuracy"] = _metric(
        "trake.event_count_accuracy",
        [int(bool(row.get("event_count_exact"))) for row in trake_rows if row.get("event_count_exact") is not None],
        discrete_hits=True,
    )
    return metrics


def _latencies(
    rows: Sequence[dict[str, Any]], policy: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        suite = _clean(row.get("suite"))
        for stage, raw in (row.get("timing_seconds") or {}).items():
            value = _as_float(raw)
            if suite and value is not None and value >= 0:
                grouped[f"{suite}.{stage}"].append(value)

    patterns = list((policy.get("latency") or {}).get("remote_or_nondeterministic_stage_patterns") or [])

    def scope(name: str) -> str:
        import fnmatch

        if any(name == pattern or fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            return "remote"
        # End-to-end TRAKE contains live decomposition even in fast mode.
        if name in {"trake.wall", "trake.core_total"}:
            return "remote"
        if name in {
            "kis.translation_rewrite",
            "qa.translation_rewrite",
            "qa.total",
            "qa.qa_total",
            "qa.wall",
            "qa.total_with_answer",
        }:
            return "remote"
        return "local"

    output: dict[str, dict[str, Any]] = {}
    for name, values in sorted(grouped.items()):
        stats = eval_core.summarize_latency(values) if eval_core is not None else _latency_stats(values)
        output[name] = {**stats, "scope": scope(name)}
    return output


def _error_counters(
    suites: set[str],
    case_rows: Sequence[dict[str, Any]],
    warmup_rows: Sequence[dict[str, Any]],
) -> dict[str, int]:
    counters: dict[str, int] = {}
    for suite in ("kis", "qa", "trake"):
        counters[f"{suite}.case_errors"] = sum(
            int(row.get("suite") == suite and bool(row.get("error"))) for row in case_rows
        )
        counters[f"{suite}.warmup_errors"] = sum(
            int(row.get("suite") == suite and bool(row.get("error"))) for row in warmup_rows
        )
    counters["qa.answer_errors"] = sum(
        int(row.get("suite") == "qa" and bool(row.get("answer_error"))) for row in case_rows
    )
    counters["total_case_errors"] = sum(int(bool(row.get("error"))) for row in case_rows)
    counters["total_warmup_errors"] = sum(int(bool(row.get("error"))) for row in warmup_rows)
    return counters


def _model_inventory(runtime_status: dict[str, Any] | None) -> dict[str, Any]:
    stable_runtime = dict(runtime_status or {})
    stable_runtime.pop("initialization_seconds", None)
    inventory: dict[str, Any] = {"runtime": stable_runtime}
    for name, path in {
        "siglip": ROOT / "data" / "index_siglip2" / "model_info.json",
        "pe_core": ROOT / "data" / "index_pe_core" / "model_info.json",
        "objects": ROOT / "data" / "index_objects" / "model_info.json",
        "kis_text": ROOT / "data" / "index_kis_text" / "model_info.json",
    }.items():
        try:
            inventory[name] = _load_json(path)
        except Exception as exc:
            inventory[name] = {"path": str(path), "error": _error_text(exc)}
    return inventory


def _failure_rows(
    cases: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
    suites: set[str],
    repeats: int,
    qa_answers: bool,
    error: str,
    *,
    kis_depth: int,
    qa_depth: int,
    qa_candidate_depth: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    kis_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    trake_rows: list[dict[str, Any]] = []
    kis_section = manifest.get("kis") if isinstance(manifest.get("kis"), dict) else {}
    diagnostic = {_clean(value) for value in kis_section.get("diagnostic_only_case_ids", [])}
    gold_field = _clean(kis_section.get("gold_video_field")) or None
    for repeat in range(1, repeats + 1):
        if "kis" in suites:
            for case in cases["kis"]:
                gold = _gold_videos(case, configured_field=gold_field)
                kis_rows.append(
                    {
                        "suite": "kis", "case_id": case["case_id"], "repeat": repeat,
                        "gold_video_ids": gold, "diagnostic_only": case["case_id"] in diagnostic,
                        "predictions": [], "video_rank": None, "unique_video_rank": None,
                        "requested_depth": kis_depth, "result_count": 0, "unique_video_count": 0,
                        "frame_ground_truth": _legacy_frame_ground_truth(case, gold),
                        "evidence_frame_rank": None, "timing_seconds": {}, "error": error,
                    }
                )
        if "qa" in suites:
            for case in cases["qa"]:
                gold = _gold_videos(case)
                qa_rows.append(
                    {
                        "suite": "qa", "case_id": case["case_id"], "repeat": repeat,
                        "gold_video_ids": gold, "evidence_ground_truth": _frame_ground_truth(case.get("evidence_ground_truth"), default_videos=gold),
                        "predictions": [], "candidate_videos": [], "text_evidence": [],
                        "requested_visual_depth": qa_depth,
                        "candidate_video_depth_limit": qa_candidate_depth,
                        "visual_result_count": 0,
                        "video_rank": None, "visual_video_rank": None, "evidence_frame_rank": None,
                        "answer_requested": qa_answers, "answer": None, "answer_scores": None,
                        "selected_evidence_frame_correct": 0 if qa_answers else None,
                        "answer_error": error if qa_answers else None, "timing_seconds": {}, "error": error,
                    }
                )
        if "trake" in suites:
            for case in cases["trake"]:
                gold = _gold_videos(case)
                canonical, annotated = _event_ground_truth(case, gold)
                trake_rows.append(
                    {
                        "suite": "trake", "case_id": case["case_id"], "repeat": repeat,
                        "gold_video_ids": gold, "canonical_event_count": len(canonical),
                        "event_ground_truth": annotated, "event_ground_truth_available": bool(annotated),
                        "predictions": [], "video_rank": None, "unique_video_rank": None,
                        "result_count": 0, "unique_video_count": 0,
                        "event_count_exact": 0 if canonical else None, "target_sequence_score": None,
                        "original_frame_order_correct": None, "timing_seconds": {}, "error": error,
                    }
                )
    return kis_rows, qa_rows, trake_rows


def _comparison(
    baseline_path: Path,
    candidate_path: Path,
    *,
    policy_path: Path | None,
    waiver_path: Path | None,
) -> dict[str, Any]:
    if eval_core is None:
        raise RuntimeError("scripts/aic2026_eval_core.py is required for comparison")
    baseline = _load_json(baseline_path)
    candidate = _load_json(candidate_path)
    policy = _load_json(policy_path) if policy_path and policy_path.exists() else None
    waivers = _load_json(waiver_path) if waiver_path else None
    return eval_core.compare_snapshots(
        baseline,
        candidate,
        policy=policy,
        waivers=waivers,
    )


def _effective_protocol(
    manifest: dict[str, Any],
    *,
    suites: set[str],
    profile: str,
    top_depth: int,
    kis_depth: int,
    repeats: int,
    warmup_runs: int,
    kis_search_mode: str,
    qa_search_mode: str,
    trake_mode: str,
    qa_answers: bool,
    qa_text_top_k: int,
    query_field: str | None,
) -> dict[str, Any]:
    return {
        "metric_contract_version": "aic2026-eval-metrics/v1",
        "evaluator_implementation": _evaluator_identity(),
        "manifest_protocol": _json_safe(manifest.get("protocol") or {}),
        "warmup_definitions": _json_safe(manifest.get("warmups") or {}),
        "selected_suites": sorted(suites),
        "kis_profile": profile,
        "result_depth": top_depth,
        "kis_result_depth": kis_depth,
        "timed_repetitions_per_case": repeats,
        "warmup_runs_per_task": warmup_runs,
        "warmups_are_scored": False,
        "kis_search_mode": kis_search_mode,
        "qa_search_mode": qa_search_mode,
        "trake_mode": trake_mode,
        "qa_live_answers": qa_answers,
        "qa_text_top_k": qa_text_top_k,
        "kis_query_field_override": query_field,
        "persistent_translation_cache": False,
        "in_process_result_cache": False,
        "qa_result_cache_control": "clear KIS process-local _result_cache immediately before every QA evidence call",
        "minimum_recall_depth": max(REQUIRED_CUTOFFS),
        "cutoffs": list(REQUIRED_CUTOFFS),
        "clock": "time.perf_counter",
    }


def _workload(
    manifest: dict[str, Any],
    cases: dict[str, list[dict[str, Any]]],
    suites: set[str],
    metrics: dict[str, dict[str, Any]],
    *,
    kis_query_field: str | None,
) -> dict[str, Any]:
    canonical_cases: dict[str, list[dict[str, Any]]] = {}
    if "kis" in suites:
        section = manifest.get("kis") if isinstance(manifest.get("kis"), dict) else {}
        gold_field = _clean(section.get("gold_video_field")) or None
        diagnostic = {_clean(value) for value in section.get("diagnostic_only_case_ids", [])}
        canonical_cases["kis"] = [
            {
                "case_id": case["case_id"],
                "query": _query_for_kis(case, section, kis_query_field),
                "gold_video_ids": _gold_videos(case, configured_field=gold_field),
                "frame_ground_truth": _legacy_frame_ground_truth(
                    case, _gold_videos(case, configured_field=gold_field)
                ),
                "diagnostic_only": case["case_id"] in diagnostic or bool(case.get("expected_ambiguous")),
            }
            for case in cases["kis"]
        ]
    if "qa" in suites:
        canonical_cases["qa"] = []
        for case in cases["qa"]:
            gold = _gold_videos(case)
            canonical_cases["qa"].append(
                {
                    "case_id": case["case_id"],
                    "event_description": _clean(case.get("event_description")),
                    "question": _clean(case.get("question")),
                    "gold_video_ids": gold,
                    "answer_ground_truth": _json_safe(case.get("answer_ground_truth") or {}),
                    "evidence_ground_truth": _frame_ground_truth(
                        case.get("evidence_ground_truth"), default_videos=gold
                    ),
                }
            )
    if "trake" in suites:
        canonical_cases["trake"] = []
        for case in cases["trake"]:
            gold = _gold_videos(case)
            canonical, annotated = _event_ground_truth(case, gold)
            canonical_cases["trake"].append(
                {
                    "case_id": case["case_id"],
                    "query": _clean(case.get("query")),
                    "gold_video_ids": gold,
                    "canonical_event_ids": [
                        _clean(event.get("event_id") or f"E{index}")
                        for index, event in enumerate(canonical, start=1)
                    ],
                    "annotated_events": annotated,
                }
            )
    return {
        "metric_contract_version": "aic2026-eval-metrics/v1",
        "evaluator_implementation": _evaluator_identity(),
        "manifest_schema_version": manifest.get("schema_version"),
        "suite_id": manifest.get("suite_id"),
        "data_expectations": {
            **_json_safe(manifest.get("data_expectations") or {}),
            "ocr_frame_records": int(
                ((manifest.get("data_expectations") or {}).get("ocr_frame_records"))
                or 177_321
            ),
        },
        "selected_suites": sorted(suites),
        "cutoffs": list(REQUIRED_CUTOFFS),
        # Availability/protection/denominators are result state, never workload
        # identity.  Otherwise a truncation bug could evade the gate by making
        # the candidate snapshot merely "incomparable".
        "metric_definitions": sorted(metrics),
        "cases": canonical_cases,
    }


def _run_command(args: argparse.Namespace) -> int:
    manifest_path = _resolve_path(args.manifest)
    output_path = _resolve_path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"snapshot already exists: {output_path}; use --overwrite only when replacement is intentional"
        )

    manifest, cases = _load_manifest(manifest_path)
    suites = set(args.suites or ("kis", "qa", "trake"))
    manifest_protocol = manifest.get("protocol") or {}
    profile = args.profile or _clean(manifest_protocol.get("kis_profile")) or "competition"
    top_depth = max(100, int(args.top_depth or manifest_protocol.get("result_depth") or 100))
    kis_depth = max(
        100,
        int(args.kis_depth or manifest_protocol.get("kis_result_depth") or 2000),
    )
    repeats = max(1, int(args.repeats or manifest_protocol.get("timed_repetitions_per_case") or 1))
    warmup_runs = max(0, int(args.warmup_runs if args.warmup_runs is not None else manifest_protocol.get("warmup_runs_per_task", 1)))
    default_search = _clean(manifest_protocol.get("search_mode")) or "auto"
    kis_search_mode = args.kis_search_mode or default_search
    qa_search_mode = args.qa_search_mode or default_search
    trake_mode = args.trake_mode or _clean((manifest_protocol.get("trake") or {}).get("mode")) or "fast"
    qa_answer_mode = _clean((manifest_protocol.get("qa") or {}).get("answer_mode"))
    if args.qa_answer is None:
        qa_answers = bool(os.getenv("OPENAI_API_KEY")) and qa_answer_mode in {
            "live_when_openai_api_key_is_available", "live", "enabled"
        }
    else:
        qa_answers = bool(args.qa_answer)
    if qa_answers and not os.getenv("OPENAI_API_KEY"):
        print("WARNING: live QA answers requested but OPENAI_API_KEY is unavailable; failures will be scored as misses.", flush=True)

    policy_path = _resolve_path(args.policy) if args.policy else DEFAULT_POLICY
    policy = _load_json(policy_path) if policy_path.exists() else {}
    print(
        f"AIC2026 evaluation: suites={','.join(sorted(suites))} depth={top_depth} kis_depth={kis_depth} "
        f"repeats={repeats} warmups={warmup_runs} qa_answers={qa_answers}",
        flush=True,
    )
    print("Auditing local data/index identity...", flush=True)
    expected_ocr = int(
        ((manifest.get("data_expectations") or {}).get("ocr_frame_records")) or 177_321
    )
    ocr_audit = (
        _ocr_completeness(expected_ocr)
        if args.ocr_audit
        else {"skipped": True, "expected_ocr_frame_records": expected_ocr}
    )
    signatures = _data_signatures()
    canonical_dataset = _canonical_dataset_identity()
    environment = _environment()
    git = _git_state()

    runtime: Runtime | None = None
    runtime_status: dict[str, Any] | None = None
    fatal_error: str | None = None
    warmup_rows: list[dict[str, Any]] = []
    warmup_timings: list[dict[str, Any]] = []
    try:
        print("Loading one shared retrieval runtime...", flush=True)
        runtime = Runtime(
            suites=suites,
            profile=profile,
            top_depth=top_depth,
            trake_final_depth=top_depth,
        )
        runtime_status = runtime.status()
        warmup_rows, warmup_timings = _run_warmups(
            runtime,
            manifest,
            suites=suites,
            warmup_runs=warmup_runs,
            top_depth=top_depth,
            kis_depth=kis_depth,
            kis_search_mode=kis_search_mode,
            qa_search_mode=qa_search_mode,
            trake_mode=trake_mode,
            qa_answer=qa_answers,
        )
        kis_rows = (
            _run_kis_cases(
                runtime, cases["kis"], manifest.get("kis") or {}, repeats=repeats,
                top_depth=kis_depth, search_mode=kis_search_mode,
                query_field=args.kis_query_field, fail_fast=args.fail_fast,
            )
            if "kis" in suites
            else []
        )
        qa_rows = (
            _run_qa_cases(
                runtime, cases["qa"], repeats=repeats, top_depth=top_depth,
                text_top_k=args.qa_text_top_k, search_mode=qa_search_mode,
                run_answers=qa_answers, fail_fast=args.fail_fast,
            )
            if "qa" in suites
            else []
        )
        trake_rows = (
            _run_trake_cases(
                runtime, cases["trake"], repeats=repeats, top_depth=top_depth,
                mode=trake_mode, fail_fast=args.fail_fast,
            )
            if "trake" in suites
            else []
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        fatal_error = _error_text(exc)
        traceback.print_exc()
        kis_rows, qa_rows, trake_rows = _failure_rows(
            cases,
            manifest,
            suites,
            repeats,
            qa_answers,
            fatal_error,
            kis_depth=kis_depth,
            qa_depth=top_depth,
            qa_candidate_depth=max(3, min(20, int(os.getenv("AIC_QA_VIDEO_K", "10")))),
        )

    all_rows = [*kis_rows, *qa_rows, *trake_rows]
    metrics = _aggregate_metrics(
        kis_rows, qa_rows, trake_rows, qa_answers_enabled=qa_answers
    )
    latencies = _latencies(all_rows, policy)
    errors = _error_counters(suites, all_rows, warmup_rows)
    protocol = _effective_protocol(
        manifest,
        suites=suites,
        profile=profile,
        top_depth=top_depth,
        kis_depth=kis_depth,
        repeats=repeats,
        warmup_runs=warmup_runs,
        kis_search_mode=kis_search_mode,
        qa_search_mode=qa_search_mode,
        trake_mode=trake_mode,
        qa_answers=qa_answers,
        qa_text_top_k=args.qa_text_top_k,
        query_field=args.kis_query_field,
    )
    workload = _workload(
        manifest,
        cases,
        suites,
        metrics,
        kis_query_field=args.kis_query_field,
    )

    def content_identity(signature: dict[str, Any]) -> dict[str, Any]:
        return {
            key: signature.get(key)
            for key in (
                "exists", "kind", "size_bytes", "file_count",
                "sample_sha256", "content_signature_sha256",
            )
            if key in signature
        }

    dataset_inventory = {
        **canonical_dataset,
        "ground_truth_fingerprint": _sha256_json(workload["cases"]),
    }
    index_inventory = {
        key: content_identity(signatures[key]) for key in ("siglip", "pe_core", "objects", "kis_text")
    }
    index_inventory["ocr_completeness"] = ocr_audit
    index_inventory["combined_fingerprint_sha256"] = _sha256_json(index_inventory)
    models = _model_inventory(runtime_status)
    machine_identity = {
        key: environment.get(key)
        for key in (
            "platform", "system", "release", "machine", "processor",
            "python", "cpu_logical_count", "memory_bytes", "gpu", "packages",
        )
    }
    system_identity = {
        "git": git,
        "indexes": index_inventory,
        "models": models,
        "sut_environment": environment.get("relevant_environment") or {},
        "openai_api_key_available": environment.get("openai_api_key_available"),
    }
    metadata = {
        "harness": {
            "runner": str(Path(__file__).resolve()),
            "core": str((ROOT / "scripts" / "aic2026_eval_core.py").resolve()),
            "manifest": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "policy": str(policy_path) if policy_path.exists() else None,
            "command": [sys.executable, *sys.argv],
        },
        "git": git,
        "runtime": runtime_status or {},
        "initialization_seconds": (runtime.initialization_seconds if runtime is not None else {}),
        "warmups": {
            "rows": warmup_rows,
            "latencies": _aggregate_timing_samples(warmup_timings),
        },
        "ocr_index_completeness": ocr_audit,
        "data_layout_signatures": signatures,
        "machine_fingerprint": _sha256_json(machine_identity),
        "system_fingerprint": _sha256_json(system_identity),
        "process_environment": {
            "sut_configuration": environment.get("relevant_environment") or {},
            "openai_api_key_available": environment.get("openai_api_key_available"),
            "python_executable": environment.get("python_executable"),
        },
        "fatal_error": fatal_error,
        "suite_counts": {
            suite: {
                "defined_cases": len(cases[suite]),
                "timed_rows": sum(int(row.get("suite") == suite) for row in all_rows),
                "errors": errors[f"{suite}.case_errors"],
            }
            for suite in ("kis", "qa", "trake")
        },
    }

    if eval_core is None:
        raise RuntimeError("scripts/aic2026_eval_core.py is required to build a snapshot")
    snapshot = eval_core.make_snapshot(
        suite_id=_clean(manifest.get("suite_id")) or "aic2026-local-eval",
        workload=workload,
        protocol=protocol,
        dataset=dataset_inventory,
        indexes=index_inventory,
        models=models,
        environment=machine_identity,
        metrics=metrics,
        latencies=latencies,
        errors=errors,
        cases=all_rows,
        metadata=metadata,
    )
    eval_core.write_json_atomic(output_path, snapshot)
    print(f"Snapshot saved: {output_path}", flush=True)
    for name, record in sorted(metrics.items()):
        if record.get("denominator"):
            print(f"  {name}: {record.get('value'):.6f} ({record.get('hit_count', record.get('sample_sum'))}/{record.get('denominator')})")

    execution_error_count = (
        errors["total_case_errors"]
        + errors["total_warmup_errors"]
        + (errors["qa.answer_errors"] if qa_answers else 0)
    )
    exit_code = 0 if not fatal_error and execution_error_count == 0 else 2
    if args.compare_to:
        baseline_path = _resolve_path(args.compare_to)
        report = _comparison(
            baseline_path,
            output_path,
            policy_path=policy_path,
            waiver_path=_resolve_path(args.waivers) if args.waivers else None,
        )
        comparison_path = (
            _resolve_path(args.comparison_output)
            if args.comparison_output
            else output_path.with_suffix(".comparison.json")
        )
        if comparison_path.exists() and not args.overwrite:
            raise FileExistsError(f"comparison report exists: {comparison_path}; use --overwrite")
        eval_core.write_json_atomic(comparison_path, report)
        print(f"Gate status: {report.get('status')} ({comparison_path})", flush=True)
        report_exit = int(report.get("exit_code", 5))
        # A passing comparison cannot erase the fact that this execution was
        # incomplete (for example, both snapshots happened to share an API
        # failure).  Nonzero gate outcomes retain their more specific code.
        exit_code = exit_code if report_exit == 0 and exit_code != 0 else report_exit
    return exit_code


def _compare_command(args: argparse.Namespace) -> int:
    baseline = _resolve_path(args.baseline)
    candidate = _resolve_path(args.candidate)
    policy = _resolve_path(args.policy) if args.policy else DEFAULT_POLICY
    report = _comparison(
        baseline,
        candidate,
        policy_path=policy,
        waiver_path=_resolve_path(args.waivers) if args.waivers else None,
    )
    if args.output:
        output = _resolve_path(args.output)
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"comparison report exists: {output}; use --overwrite")
        assert eval_core is not None
        eval_core.write_json_atomic(output, report)
        print(f"Comparison saved: {output}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report.get("exit_code", 5))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and regression-gate machine-readable local AIC2026 evaluations."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run selected suites and save an immutable snapshot")
    run.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    run.add_argument("--output", default=str(DEFAULT_SNAPSHOT))
    run.add_argument("--overwrite", action="store_true", help="explicitly replace an existing output/report")
    run.add_argument("--suites", nargs="+", choices=("kis", "qa", "trake"), default=None)
    run.add_argument("--profile", choices=("fast", "competition", "best"))
    run.add_argument("--top-depth", type=int)
    run.add_argument(
        "--kis-depth",
        type=int,
        help="KIS frame depth before unique-video dedup (manifest default: 2000)",
    )
    run.add_argument("--repeats", type=int)
    run.add_argument("--warmup-runs", type=int)
    run.add_argument("--kis-search-mode", choices=("fast", "auto", "dual", "pe"))
    run.add_argument("--qa-search-mode", choices=("fast", "auto", "dual", "pe"))
    run.add_argument("--trake-mode", choices=("fast", "deep"))
    run.add_argument("--kis-query-field")
    run.add_argument("--qa-text-top-k", type=int, default=20)
    run.add_argument(
        "--qa-answer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run live answer generation; default follows manifest and API-key availability",
    )
    run.add_argument(
        "--ocr-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify OCR source/index record identity (enabled by default)",
    )
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument("--policy", default=str(DEFAULT_POLICY))
    run.add_argument("--compare-to", help="optionally gate the new snapshot against this baseline")
    run.add_argument("--waivers", help="optional pinned, expiring tradeoff waiver JSON")
    run.add_argument("--comparison-output")
    run.set_defaults(handler=_run_command)

    compare = subparsers.add_parser("compare", help="compare two existing snapshots without loading models")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--policy", default=str(DEFAULT_POLICY))
    compare.add_argument("--waivers")
    compare.add_argument("--output")
    compare.add_argument("--overwrite", action="store_true")
    compare.set_defaults(handler=_compare_command)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        return int(args.handler(args))
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {_error_text(exc)}", file=sys.stderr)
        return 2


def _event_ground_truth(case: dict[str, Any], gold: Sequence[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    canonical = [dict(item) for item in case.get("canonical_events", []) if isinstance(item, dict)]
    annotated: list[dict[str, Any]] = []
    for ordinal, event in enumerate(canonical, start=1):
        frames = _frame_ground_truth(event.get("evidence_ground_truth"), default_videos=gold)
        if not frames:
            continue
        annotated.append(
            {
                "event_id": _clean(event.get("event_id") or f"E{ordinal}"),
                "canonical_ordinal": ordinal - 1,
                "description": _clean(event.get("description")),
                "gt_video_id": _video_id(frames[0].get("video_id") or (gold[0] if gold else "")),
                "accepted_keyframe_ids": [frame["keyframe_id"] for frame in frames if frame.get("keyframe_id")],
                "accepted_frame_ids": [frame["frame_id"] for frame in frames if frame.get("frame_id") is not None],
                "accepted_frame_ranges": [
                    [frame["frame_start"], frame["frame_end"]]
                    for frame in frames
                    if frame.get("frame_start") is not None and frame.get("frame_end") is not None
                ],
                "frames": frames,
            }
        )
    return canonical, annotated


def _run_trake_cases(
    runtime: Runtime,
    cases: Sequence[dict[str, Any]],
    *,
    repeats: int,
    top_depth: int,
    mode: str,
    fail_fast: bool,
) -> list[dict[str, Any]]:
    assert runtime.trake is not None
    rows: list[dict[str, Any]] = []
    total = len(cases) * repeats
    current = 0
    for repeat in range(1, repeats + 1):
        for case in cases:
            current += 1
            case_id = case["case_id"]
            query = _clean(case.get("query"))
            gold = _gold_videos(case)
            canonical, annotated = _event_ground_truth(case, gold)
            row: dict[str, Any] = {
                "suite": "trake",
                "case_id": case_id,
                "repeat": repeat,
                "query": query,
                "gold_video_ids": gold,
                "canonical_event_count": len(canonical),
                "event_ground_truth": annotated,
                "event_ground_truth_available": bool(annotated),
                "error": None,
            }
            started = time.perf_counter()
            native: dict[str, Any] = {}
            try:
                if not query or not gold:
                    raise ValueError("TRAKE case requires query and gold_video_ids")
                payload = runtime.trake.run(query, mode=mode)
                native = dict(payload.get("timing_seconds") or {})
                predictions = [
                    _compact_result(item, mapping=runtime.mapping)
                    for item in list(payload.get("results") or [])[:top_depth]
                    if isinstance(item, dict)
                ]
                decomposition = payload.get("decomposition") or {}
                decomposed_events = [
                    {
                        key: _json_safe(event.get(key))
                        for key in ("event_id", "anchor", "visual", "focus", "modalities", "ocr_text", "asr_text", "objects")
                        if key in event
                    }
                    for event in decomposition.get("events", [])
                    if isinstance(event, dict)
                ]
                target = min(
                    gold,
                    key=lambda video: (_unique_video_rank(predictions, [video]) or 10**9),
                )
                if eval_core is not None:
                    scoring = eval_core.score_trake_results(
                        predictions, target, annotated, cutoffs=REQUIRED_CUTOFFS
                    )
                else:
                    scoring = {}
                target_result = next(
                    (
                        (index, result)
                        for index, result in enumerate(predictions, start=1)
                        if _video_id(result.get("video_id")) == _video_id(target)
                    ),
                    None,
                )
                sequence_score = None
                frame_order_correct = None
                if target_result is not None and annotated:
                    target_rank, target_row = target_result
                    if eval_core is not None:
                        sequence_score = eval_core.score_trake_sequence(
                            target_row.get("sequence") or [], annotated, video_id=target
                        )
                    selected_frames = [
                        _as_int(frame.get("frame_id"))
                        for frame in target_row.get("sequence") or []
                    ]
                    if selected_frames and all(value is not None for value in selected_frames):
                        frame_order_correct = selected_frames == sorted(selected_frames) and len(set(selected_frames)) == len(selected_frames)
                row.update(
                    predictions=predictions,
                    result_count=len(predictions),
                    unique_video_count=len(
                        {_video_id(item.get("video_id")) for item in predictions if _video_id(item.get("video_id"))}
                    ),
                    video_rank=_first_video_rank(predictions, gold),
                    unique_video_rank=_unique_video_rank(predictions, gold),
                    target_video_scored=target,
                    decomposition={
                        "query_english": decomposition.get("query_english"),
                        "context": decomposition.get("context"),
                        "decomposer_model": decomposition.get("decomposer_model"),
                        "decomposer_usage": _json_safe(decomposition.get("decomposer_usage") or {}),
                        "decomposer_attempts": decomposition.get("decomposer_attempts"),
                        "events": decomposed_events,
                    },
                    decomposed_event_count=len(decomposed_events),
                    event_count_exact=int(len(decomposed_events) == len(canonical)) if canonical else None,
                    scoring=_json_safe(scoring),
                    target_sequence_score=_json_safe(sequence_score),
                    original_frame_order_correct=frame_order_correct,
                    diagnostics={
                        "global_siglip_rescue": _json_safe(payload.get("global_siglip_rescue") or {}),
                        "config": _json_safe(payload.get("config") or {}),
                    },
                )
            except Exception as exc:
                row["error"] = _error_text(exc)
                row.setdefault("predictions", [])
                row.setdefault("result_count", 0)
                row.setdefault("unique_video_count", 0)
                row.setdefault("video_rank", None)
                row.setdefault("unique_video_rank", None)
                row.setdefault("decomposition", {"events": []})
                row.setdefault("decomposed_event_count", 0)
                row.setdefault("event_count_exact", 0 if canonical else None)
                row.setdefault("scoring", {})
                row.setdefault("target_sequence_score", None)
                row.setdefault("original_frame_order_correct", None)
                if fail_fast:
                    raise
            native["wall"] = time.perf_counter() - started
            row["timing_seconds"] = native
            rows.append(row)
            print(
                f"[TRAKE {current}/{total}] {case_id}: "
                + (row["error"] or f"video_rank={row.get('unique_video_rank') or 'MISS'} wall={native['wall']:.3f}s"),
                flush=True,
            )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
