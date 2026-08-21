from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = ROOT / "ui"
DATA_DIR = ROOT / "data"
ANSWER_DIR = ROOT / "answer"
KEYFRAMES_DIR = DATA_DIR / "keyframes"
VIDEOS_DIR = DATA_DIR / "videos"
META_PATH = DATA_DIR / "index_siglip2" / "metadata.jsonl"
MAPPING_DIR = DATA_DIR / "mapping" / "map-keyframes"
KIS_PROFILE = os.getenv("AIC_KIS_PROFILE", "competition").strip().lower() or "competition"
DEMO_MODE = os.getenv("AIC_UI_DEMO", "0").strip().lower() in {"1", "true", "yes", "on"}
KIS_EXPORT_BUILD = "temporal-kis-v1-20260820"
SUBMISSION_EXPORT_BUILD = "aic2026-gpt56-explicit-events-v10-20260820"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    result_limit: int = Field(default=30, ge=1, le=100)
    # KIS: fast|auto|dual|pe. TRAKE: fast|deep. None selects task default.
    mode: str | None = None


class KISExportRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="auto", min_length=2, max_length=16)
    query_no: int = Field(default=1, ge=1, le=9999)
    query_id: str | None = Field(default=None, max_length=64)


class SubmissionExportRequest(BaseModel):
    task: str = Field(min_length=2, max_length=16)
    rows: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    query_no: int = Field(default=1, ge=1, le=9999)
    query_id: str | None = Field(default=None, max_length=64)


class QATop100ExportRequest(BaseModel):
    event_description: str = Field(min_length=1, max_length=4000)
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=100)
    mode: str = Field(default="auto", min_length=2, max_length=16)
    query_no: int = Field(default=1, ge=1, le=9999)
    query_id: str | None = Field(default=None, max_length=64)


class TrakeTop100ExportRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="deep", min_length=2, max_length=16)
    query_no: int = Field(default=1, ge=1, le=9999)
    query_id: str | None = Field(default=None, max_length=64)
    # Exact UI job identity.  This removes the fragile query/mode lookup that
    # could fail even while a completed result was visibly rendered.
    job_id: str | None = Field(default=None, max_length=64)
    # Exact currently-visible prefix from the browser.  This preserves both
    # final VLM ranking and any operator frame edits before appending the
    # same-run hidden DANTE tail.
    visible_rows: list[dict[str, Any]] = Field(default_factory=list, max_length=100)


class SimilarRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=128)
    keyframe_id: str = Field(min_length=1, max_length=128)
    result_limit: int = Field(default=50, ge=1, le=100)
    mode: str = "dual"


class QAEvidenceRequest(BaseModel):
    # AIC2026 Q&A explicitly provides an event description plus a question.
    # Keep them separate so retrieval is not polluted by generic WH wording.
    event_description: str = Field(min_length=1, max_length=4000)
    question: str = Field(min_length=1, max_length=2000)
    result_limit: int = Field(default=20, ge=1, le=100)
    mode: str | None = None


class QAAnswerRequest(BaseModel):
    event_description: str = Field(min_length=1, max_length=4000)
    question: str = Field(min_length=1, max_length=2000)
    candidates: list[dict[str, Any]] = Field(default_factory=list, max_length=40)
    text_evidence: list[dict[str, Any]] = Field(default_factory=list, max_length=100)


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, query: str, task: str = "trake") -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            # Bound operator-session history so a long competition run cannot
            # grow this in-memory dictionary forever.
            if len(self._jobs) >= 200:
                oldest = sorted(self._jobs.values(), key=lambda x: x.get("updated_at", 0.0))[:50]
                for item in oldest:
                    self._jobs.pop(str(item.get("id")), None)
            self._jobs[job_id] = {
                "id": job_id,
                "task": task,
                "query": query,
                "status": "queued",
                "created_at": time.time(),
                "updated_at": time.time(),
                "result": None,
                "error": None,
            }
        return job_id

    def patch(self, job_id: str, **values: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(values)
            job["updated_at"] = time.time()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def latest_done(self, *, task: str, query: str, mode: str | None = None) -> dict[str, Any] | None:
        query = str(query or "").strip()
        mode = str(mode or "").strip().lower()
        with self._lock:
            matches = []
            for job in self._jobs.values():
                if str(job.get("task") or "") != task:
                    continue
                if str(job.get("status") or "") != "done":
                    continue
                if str(job.get("query") or "").strip() != query:
                    continue
                if mode:
                    result_mode = str((job.get("result") or {}).get("mode") or "").strip().lower()
                    if result_mode and result_mode != mode:
                        continue
                matches.append(job)
            if not matches:
                return None
            latest = max(matches, key=lambda item: float(item.get("updated_at") or 0.0))
            return dict(latest)


class SharedRetrievalRuntime:
    """One SigLIP/index instance shared by KIS and TRAKE."""

    def __init__(self) -> None:
        self.engine = None
        self.loading = False
        self.error: str | None = None
        self._lock = threading.Lock()

    def ensure(self):
        if DEMO_MODE:
            return None
        if self.engine is not None:
            return self.engine
        with self._lock:
            if self.engine is not None:
                return self.engine
            self.loading = True
            self.error = None
            try:
                from src.retrieval import RetrievalEngine
                self.engine = RetrievalEngine()
                return self.engine
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.loading = False


shared_retrieval = SharedRetrievalRuntime()


class Runtime:
    """Keep the heavy TRAKE pipeline alive between searches."""

    def __init__(self) -> None:
        self.pipeline = None
        self.loading = False
        self.loaded = False
        self.error: str | None = None
        self._lock = threading.Lock()

    def ensure(self):
        if DEMO_MODE:
            return None
        if self.pipeline is not None:
            return self.pipeline
        with self._lock:
            if self.pipeline is not None:
                return self.pipeline
            self.loading = True
            self.error = None
            try:
                from src.tasks.trake import TrakePipeline

                self.pipeline = TrakePipeline(retrieval_engine=shared_retrieval.ensure())
                self.loaded = True
                return self.pipeline
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.loading = False


class KISRuntime:
    """Keep one competition KIS pipeline warm between interactive searches."""

    def __init__(self) -> None:
        self.pipeline = None
        self.loading = False
        self.loaded = False
        self.error: str | None = None
        self._lock = threading.Lock()

    def ensure(self):
        if DEMO_MODE:
            return None
        if self.pipeline is not None:
            return self.pipeline
        with self._lock:
            if self.pipeline is not None:
                return self.pipeline
            self.loading = True
            self.error = None
            try:
                from src.tasks.kis import KISConfig, KISPipeline

                config = KISConfig.for_profile(KIS_PROFILE)
                self.pipeline = KISPipeline(config, retrieval_engine=shared_retrieval.ensure())
                # Warm PE text encoder in the background startup worker so the
                # operator does not pay model-load latency on the first DUAL/PE
                # search. Disable with AIC_WARM_PE_TEXT=0 if memory is tight.
                if os.getenv("AIC_WARM_PE_TEXT", "1").strip().lower() not in {"0", "false", "no", "off"}:
                    pe = getattr(self.pipeline, "pe", None)
                    if pe is not None and getattr(pe, "ready", False):
                        try:
                            pe.warm_text_encoder()
                        except Exception as exc:
                            print(f"[UI] PE-Core warmup skipped: {exc}")
                self.loaded = True
                return self.pipeline
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.loading = False


class QARuntime:
    """Reuse the warm KIS runtime; only the optional answer call touches an API."""

    def __init__(self) -> None:
        self.pipeline = None
        self._lock = threading.Lock()

    def ensure(self):
        if self.pipeline is not None:
            return self.pipeline
        with self._lock:
            if self.pipeline is not None:
                return self.pipeline
            from src.tasks.qa import QAPipeline
            self.pipeline = QAPipeline(kis_runtime.ensure())
            return self.pipeline


runtime = Runtime()
kis_runtime = KISRuntime()
qa_runtime = QARuntime()
jobs = JobStore()

_QA_EXPORT_LOCK = threading.Lock()
_QA_EXPORT_SNAPSHOTS: dict[tuple[str, str, str], dict[str, Any]] = {}

def _qa_snapshot_key(event_description: str, question: str, mode: str) -> tuple[str, str, str]:
    return (
        " ".join(str(event_description or "").split()),
        " ".join(str(question or "").split()),
        str(mode or "auto").strip().lower() or "auto",
    )

def _remember_qa_snapshot(event_description: str, question: str, mode: str, normalized: dict[str, Any]) -> None:
    key = _qa_snapshot_key(event_description, question, mode)
    with _QA_EXPORT_LOCK:
        if len(_QA_EXPORT_SNAPSHOTS) >= 50 and key not in _QA_EXPORT_SNAPSHOTS:
            oldest_key = min(_QA_EXPORT_SNAPSHOTS, key=lambda k: float(_QA_EXPORT_SNAPSHOTS[k].get("saved_at", 0.0)))
            _QA_EXPORT_SNAPSHOTS.pop(oldest_key, None)
        _QA_EXPORT_SNAPSHOTS[key] = {
            "saved_at": time.time(),
            "results": list(normalized.get("results") or [])[:100],
        }

def _get_qa_snapshot(event_description: str, question: str, mode: str) -> dict[str, Any] | None:
    key = _qa_snapshot_key(event_description, question, mode)
    with _QA_EXPORT_LOCK:
        value = _QA_EXPORT_SNAPSHOTS.get(key)
        return dict(value) if value else None
# A single operator normally submits one live query at a time. Two workers let
# KIS and TRAKE remain independent without spawning many copies of heavy models.
executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aic-ui")


class MediaResolver:
    def __init__(self) -> None:
        self._metadata: dict[tuple[str, str], dict[str, Any]] | None = None
        self._neighbors: dict[str, list[dict[str, Any]]] | None = None
        self._mapping_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._video_paths: dict[str, Path] | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _vid(value: Any) -> str:
        text = str(value or "").strip()
        return text[:-4] if text.lower().endswith(".mp4") else text

    @staticmethod
    def _kid(value: Any) -> str:
        return str(value or "").strip()

    def _load_metadata(self) -> None:
        if self._metadata is not None:
            return
        with self._lock:
            if self._metadata is not None:
                return
            by_pair: dict[tuple[str, str], dict[str, Any]] = {}
            by_video: dict[str, list[dict[str, Any]]] = {}
            if META_PATH.exists():
                with META_PATH.open("r", encoding="utf-8") as handle:
                    for fallback_index, line in enumerate(handle):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        if not isinstance(row, dict):
                            continue
                        vid = self._vid(row.get("video_id"))
                        kid = self._kid(row.get("keyframe_id"))
                        if not vid or not kid:
                            continue
                        row = dict(row)
                        row.setdefault("index", fallback_index)
                        by_pair[(vid, kid)] = row
                        by_video.setdefault(vid, []).append(row)
                for rows in by_video.values():
                    rows.sort(key=lambda r: int(r.get("index", 0) or 0))
            self._metadata = by_pair
            self._neighbors = by_video

    def _shared_kis_mapping(self):
        # When the warm KIS runtime exists, reuse its canonical metadata + fully
        # preloaded frame mapping instead of constructing a second 177k-row UI
        # dictionary or reparsing mapping CSVs. This makes thumbnail/full-image
        # requests cheap immediately after a search.
        pipeline = getattr(kis_runtime, "pipeline", None)
        return getattr(pipeline, "mapping", None) if pipeline is not None else None

    def metadata(self, video_id: str, keyframe_id: str) -> dict[str, Any]:
        shared = self._shared_kis_mapping()
        if shared is not None:
            idx = shared.metadata_index(video_id, keyframe_id)
            if idx is not None:
                return dict(shared.metadata_rows[int(idx)])
        self._load_metadata()
        assert self._metadata is not None
        return dict(self._metadata.get((self._vid(video_id), self._kid(keyframe_id)), {}))

    def mapping(self, video_id: str, keyframe_id: str) -> dict[str, Any]:
        shared = self._shared_kis_mapping()
        if shared is not None:
            return dict(shared.resolve(video_id, keyframe_id))
        vid = self._vid(video_id)
        kid = self._kid(keyframe_id)
        try:
            kid = f"{int(kid):03d}"
        except Exception:
            pass
        rows = self._mapping_cache.get(vid)
        if rows is None:
            rows = {}
            path = MAPPING_DIR / f"{vid}.csv"
            if path.exists():
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as handle:
                        for raw in csv.DictReader(handle):
                            try:
                                n = int(float(str(raw.get("n", "")).strip()))
                            except Exception:
                                continue
                            try:
                                frame_id = int(float(str(raw.get("frame_idx", "")).strip()))
                            except Exception:
                                frame_id = None
                            try:
                                ts = float(str(raw.get("pts_time", "")).strip())
                            except Exception:
                                ts = None
                            rows[f"{n:03d}"] = {
                                "frame_id": frame_id,
                                "timestamp_seconds": ts,
                            }
                except Exception:
                    rows = {}
            self._mapping_cache[vid] = rows
        return dict(rows.get(kid, {}))

    def keyframe_path(self, video_id: str, keyframe_id: str) -> Path | None:
        vid = self._vid(video_id)
        kid = self._kid(keyframe_id)
        row = self.metadata(vid, kid)
        for key in ("keyframe_path", "path", "image_path"):
            raw = row.get(key)
            if raw:
                path = Path(str(raw))
                if not path.is_absolute():
                    path = ROOT / path
                if path.exists():
                    return path.resolve()
        folder = KEYFRAMES_DIR / vid
        if folder.exists():
            exact = [folder / kid, folder / f"{kid}.jpg", folder / f"{kid}.jpeg", folder / f"{kid}.png"]
            for path in exact:
                if path.exists():
                    return path.resolve()
            try:
                numeric = int(kid)
            except Exception:
                numeric = None
            if numeric is not None:
                for width in (3, 4, 5, 6):
                    stem = f"{numeric:0{width}d}"
                    for ext in (".jpg", ".jpeg", ".png"):
                        path = folder / f"{stem}{ext}"
                        if path.exists():
                            return path.resolve()
        return None

    def _load_video_paths(self) -> None:
        if self._video_paths is not None:
            return
        with self._lock:
            if self._video_paths is not None:
                return
            indexed: dict[str, Path] = {}
            if VIDEOS_DIR.exists():
                for path in VIDEOS_DIR.rglob("*"):
                    if not path.is_file() or path.suffix.lower() not in {".mp4", ".webm", ".mkv"}:
                        continue
                    # AIC video IDs are unique across collection folders. Keep
                    # the first deterministic path if a duplicate stem exists.
                    indexed.setdefault(self._vid(path.stem), path.resolve())
            self._video_paths = indexed

    def video_path(self, video_id: str) -> Path | None:
        vid = self._vid(video_id)
        # Preserve the constant-time flat-layout fast path.
        for ext in (".mp4", ".webm", ".mkv"):
            path = VIDEOS_DIR / f"{vid}{ext}"
            if path.exists():
                return path.resolve()
        # Official/local corpora may group videos by collection directory.
        # Build one lazy immutable stem->path catalog instead of recursively
        # globbing on every video request.
        self._load_video_paths()
        assert self._video_paths is not None
        return self._video_paths.get(vid)

    def neighbors(self, video_id: str, keyframe_id: str, radius: int) -> list[dict[str, Any]]:
        vid = self._vid(video_id)
        kid = self._kid(keyframe_id)
        shared = self._shared_kis_mapping()
        if shared is not None:
            idx = shared.metadata_index(vid, kid)
            if idx is not None:
                indices = shared.neighbor_indices(int(idx), int(radius))
                return [self._frame_info(vid, shared.metadata_rows[i]) for i in indices]

        self._load_metadata()
        assert self._neighbors is not None
        rows = self._neighbors.get(vid, [])
        if rows:
            center = next((i for i, row in enumerate(rows) if self._kid(row.get("keyframe_id")) == kid), None)
            if center is not None:
                lo = max(0, center - radius)
                hi = min(len(rows), center + radius + 1)
                return [self._frame_info(vid, row) for row in rows[lo:hi]]
        folder = KEYFRAMES_DIR / vid
        if not folder.exists():
            return []
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        stems = [p.stem for p in files]
        try:
            center = stems.index(Path(kid).stem)
        except ValueError:
            return []
        lo = max(0, center - radius)
        hi = min(len(files), center + radius + 1)
        return [
            {
                "video_id": vid,
                "keyframe_id": files[i].stem,
                "image_url": f"/api/keyframe/{vid}/{files[i].stem}",
                "frame_id": None,
                "timestamp_seconds": None,
            }
            for i in range(lo, hi)
        ]

    def _frame_info(self, vid: str, row: dict[str, Any]) -> dict[str, Any]:
        kid = self._kid(row.get("keyframe_id"))
        mapped = self.mapping(vid, kid)
        frame_id = mapped.get("frame_id")
        if frame_id is None:
            for key in ("frame_id", "frame_index", "original_frame", "frame_idx"):
                if row.get(key) is not None:
                    frame_id = row.get(key)
                    break
        ts = mapped.get("timestamp_seconds")
        if ts is None:
            ts = row.get("timestamp_seconds", row.get("timestamp", row.get("time")))
        try:
            ts = float(ts) if ts is not None else None
        except Exception:
            ts = None
        return {
            "video_id": vid,
            "keyframe_id": kid,
            # Never use keyframe_id as a substitute for the original frame ID.
            "frame_id": None if frame_id is None else str(frame_id),
            "frame_mapping_valid": frame_id is not None,
            "timestamp_seconds": ts,
            "image_url": f"/api/keyframe/{vid}/{kid}",
        }



media = MediaResolver()


def normalize_payload(payload: dict[str, Any], result_limit: int, *, result_key: str = "results") -> dict[str, Any]:
    decomp = payload.get("decomposition") or {}
    events = decomp.get("events") or []
    out_results: list[dict[str, Any]] = []
    for rank, item in enumerate((payload.get(result_key) or [])[:result_limit], start=1):
        vid = MediaResolver._vid(item.get("video_id"))
        seq = []
        for frame in item.get("sequence") or []:
            kid = str(frame.get("keyframe_id") or "")
            info = media._frame_info(vid, media.metadata(vid, kid) or frame)
            alternatives = []
            for alt in frame.get("alternatives") or []:
                alt_kid = str(alt.get("keyframe_id") or "")
                if not alt_kid:
                    continue
                alt_info = media._frame_info(vid, media.metadata(vid, alt_kid) or alt)
                alt_info.update(
                    {
                        "event_id": frame.get("event_id"),
                        "semantic_score": alt.get("semantic_score"),
                        "event_score": alt.get("event_score"),
                        "local_position": alt.get("local_position"),
                        "is_selected": bool(alt.get("is_selected", False)),
                    }
                )
                alternatives.append(alt_info)
            info.update(
                {
                    "event_id": frame.get("event_id"),
                    "semantic_score": frame.get("semantic_score"),
                    "local_position": frame.get("local_position"),
                    "alternatives": alternatives,
                }
            )
            seq.append(info)
        out_results.append(
            {
                "rank": rank,
                "video_id": vid,
                "coverage": item.get("candidate_coverage"),
                "coverage_ratio": item.get("candidate_coverage_ratio"),
                "candidate_rank": item.get("candidate_rank"),
                "candidate_score": item.get("candidate_aggregate_score"),
                "dante_score": item.get("dante_score_mean", item.get("dante_score")),
                "dante_rank_before_vlm": item.get("dante_rank_before_vlm"),
                "vlm_score": item.get("vlm_score"),
                "vlm_reason": item.get("vlm_reason"),
                "vlm_phase": item.get("vlm_phase"),
                "alignment_diagnostics": item.get("alignment_diagnostics") or {},
                "sequence": seq,
                "video_url": f"/api/video/{vid}",
            }
        )
    return {
        "query": payload.get("query"),
        "version": payload.get("version"),
        "mode": payload.get("mode", "deep"),
        "events": events,
        "context": decomp.get("context"),
        "query_english": decomp.get("query_english"),
        "results": out_results,
        "timing_seconds": payload.get("timing_seconds") or {},
        "config": payload.get("config") or {},
    }


def demo_payload(query: str, result_limit: int) -> dict[str, Any]:
    events = [
        {"event_id": "E1", "anchor": "A person prepares ingredients."},
        {"event_id": "E2", "anchor": "The person cooks the main ingredient."},
        {"event_id": "E3", "anchor": "The final dish is assembled and served."},
    ]
    vids = ["L26_V406", "L29_V014", "L21_V030", "L28_V024", "L23_V013", "L26_V442", "L29_V012", "L21_V005"]
    results = []
    for i, vid in enumerate(vids[:result_limit], start=1):
        sequence = []
        for j, event in enumerate(events, start=1):
            kid = f"{90 + i * 3 + j:03d}"
            sequence.append(
                {
                    "event_id": event["event_id"],
                    "keyframe_id": kid,
                    "frame_id": str(2000 + i * 100 + j * 20),
                    "timestamp_seconds": float(10 + j * 7 + i),
                    "semantic_score": round(0.24 - i * 0.008 + j * 0.005, 4),
                    "local_position": 90 + i + j,
                    "image_url": f"/api/demo/keyframe/{vid}/{kid}?event={event['event_id']}",
                    "alternatives": [
                        {
                            "event_id": event["event_id"],
                            "keyframe_id": f"{90 + i * 3 + j + off:03d}",
                            "frame_id": str(2000 + i * 100 + j * 20 + off * 6),
                            "timestamp_seconds": float(10 + j * 7 + i + off * 1.5),
                            "semantic_score": round(0.23 - i * 0.008 + j * 0.005 - abs(off) * 0.006, 4),
                            "local_position": 90 + i + j + off,
                            "is_selected": off == 0,
                            "image_url": f"/api/demo/keyframe/{vid}/{90 + i * 3 + j + off:03d}?event={event['event_id']}",
                        }
                        for off in (0, 2, 5)
                    ],
                }
            )
        results.append(
            {
                "rank": i,
                "video_id": vid,
                "coverage": 3,
                "coverage_ratio": 1.0,
                "candidate_rank": i + 1,
                "candidate_score": round(0.18 - i * 0.005, 4),
                "dante_score": round(0.17 - i * 0.004, 4),
                "dante_rank_before_vlm": max(1, i - 1),
                "vlm_score": max(34, 98 - i * 7),
                "vlm_reason": "All three stages are visible with coherent temporal progression." if i == 1 else "Partial match; one event is less visually distinctive.",
                "vlm_phase": "refine" if i <= 5 else "coarse",
                "sequence": sequence,
                "video_url": f"/api/video/{vid}",
            }
        )
    return {
        "query": query,
        "version": "demo",
        "events": events,
        "context": "Demo temporal cooking workflow.",
        "query_english": query,
        "results": results,
        "timing_seconds": {"decomposition": 1.8, "core_total": 8.4, "vlm_rerank": 7.1, "total_end_to_end": 15.5},
        "config": {"demo": True},
    }


def run_trake_job(job_id: str, request: SearchRequest) -> None:
    jobs.patch(job_id, status="running", stage="TRAKE search")
    try:
        if DEMO_MODE:
            time.sleep(0.7)
            result = demo_payload(request.query, request.result_limit)
        else:
            pipeline = runtime.ensure()
            payload = pipeline.run(request.query, mode=(request.mode or "deep"))
            result = normalize_payload(payload, request.result_limit)
            export_payload = normalize_payload(payload, 100, result_key="export_results")
            result["export_results"] = export_payload.get("results") or []
            result["export_strategy"] = "same_run_visible_prefix_plus_dante_tail"
        jobs.patch(job_id, status="done", stage="ready", result=result)
    except Exception as exc:
        jobs.patch(job_id, status="error", stage="failed", error=str(exc))


def normalize_kis_payload(payload: dict[str, Any], result_limit: int) -> dict[str, Any]:
    results = []
    for rank, item in enumerate((payload.get("results") or [])[:result_limit], start=1):
        vid = MediaResolver._vid(item.get("video_id"))
        kid = str(item.get("keyframe_id") or "")
        # KISPipeline already uses the canonical mapping resolver. MediaResolver
        # is only a fallback for older payloads.
        frame_id = item.get("frame_id")
        timestamp = item.get("timestamp_seconds")
        if frame_id is None:
            info = media._frame_info(vid, media.metadata(vid, kid) or item)
            frame_id = info.get("frame_id")
            timestamp = info.get("timestamp_seconds")
        results.append(
            {
                "rank": rank,
                "video_id": vid,
                "keyframe_id": kid,
                "frame_id": frame_id,
                "timestamp_seconds": timestamp,
                "frame_mapping_valid": bool(item.get("frame_mapping_valid", frame_id is not None)),
                "score": item.get("score", item.get("fusion_score", item.get("cosine_score"))),
                "modalities": item.get("fusion_modalities") or [],
                # Surface explainable fusion evidence to the operator UI.
                # These are diagnostic ranks/contributions only; they never
                # change retrieval order inside the API layer.
                "modality_ranks": item.get("modality_ranks") or {},
                "modality_contributions": item.get("modality_contributions") or {},
                "base_rank": item.get("base_rank"),
                "base_score": item.get("base_score"),
                "image_url": f"/api/keyframe/{vid}/{kid}",
                "video_url": f"/api/video/{vid}",
            }
        )
    return {
        "task": payload.get("task", "textual_kis"),
        "query": payload.get("query_original"),
        "mode": payload.get("search_mode", payload.get("result_source")),
        "anchor_query": payload.get("anchor_query"),
        "visual_query": payload.get("visual_query"),
        "results": results,
        "timing_seconds": payload.get("timing_seconds") or {},
        "diagnostics": payload.get("diagnostics") or {},
        "config": payload.get("config") or {},
    }


def demo_kis_payload(query: str, result_limit: int) -> dict[str, Any]:
    vids = ["L26_V406", "L29_V014", "L21_V030", "L30_V028", "L21_V013"]
    results = []
    for i, vid in enumerate(vids[:result_limit], start=1):
        kid = f"{80+i*4:03d}"
        results.append({
            "rank": i,
            "video_id": vid,
            "keyframe_id": kid,
            "frame_id": 1800 + i * 100,
            "timestamp_seconds": 60.0 + i * 3,
            "frame_mapping_valid": True,
            "score": round(0.21 - i * 0.01, 4),
            "modalities": ["visual"] if i > 2 else (["visual", "ocr_exact"] if i == 1 else ["visual", "object"]),
            "modality_ranks": {"visual": i, **({"ocr_exact": 1} if i == 1 else {}), **({"object": 2} if i == 2 else {})},
            "modality_contributions": {"visual": 1.0 / (60 + i), **({"ocr_exact": 1.6 / 61} if i == 1 else {}), **({"object": 0.22 / 62} if i == 2 else {})},
            "base_rank": i,
            "base_score": round(0.32 - i * 0.015, 4),
            "image_url": f"/api/demo/keyframe/{vid}/{kid}?event=KIS",
            "video_url": f"/api/video/{vid}",
        })
    return {
        "task": "textual_kis",
        "query": query,
        "anchor_query": query,
        "visual_query": None,
        "results": results,
        "timing_seconds": {"siglip_search": 1.2, "total": 1.4},
        "diagnostics": {
            "active_auxiliary_branches": ["ocr_exact", "object"],
            "query_route": {"ocr": True, "speech": False, "count": False, "color": False, "spatial": False, "long_query": False},
            "object_constraints": [{"label": "motorcycle"}],
        },
        "config": {"profile": "demo"},
    }


def _official_submission_filename(query_no: int, task: str, query_id: str | None = None) -> str:
    """Return the CSV name matching the provided query file identifier.

    Trial packages may use identifiers such as ``p1-19`` (source file
    ``query-p1-19-qa.txt``), while other rounds may simply use ``19``.  The
    submission guide requires the CSV name to match the query name, so an
    integer-only exporter is not sufficient.
    """
    number = int(query_no)
    if number < 1 or number > 9999:
        raise ValueError("query_no must be between 1 and 9999")
    task_name = str(task or "").strip().lower()
    if task_name not in {"kis", "qa", "trake"}:
        raise ValueError(f"Unsupported submission task: {task_name or '<empty>'}")

    token = str(query_id or "").strip() or str(number)
    token = re.sub(r"^query-", "", token, flags=re.IGNORECASE)
    token = re.sub(r"-(kis|qa|trake)(?:\.csv|\.txt)?$", "", token, flags=re.IGNORECASE)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", token):
        raise ValueError("query_id must look like '19' or 'p1-19'")
    return f"query-{token}-{task_name}.csv"


def _kis_submission_rows(results: list[dict[str, Any]], limit: int = 100) -> list[tuple[str, int]]:
    """Return rank-preserving, mapped KIS submission rows.

    ``keyframe_id`` is intentionally ignored.  The competition submission must
    use the canonical/original ``frame_id`` exposed by the mapping layer.
    """
    max_rows = max(1, min(100, int(limit)))
    rows: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for item in results:
        video_id = MediaResolver._vid(item.get("video_id"))
        frame_id = item.get("frame_id")
        mapped = bool(item.get("frame_mapping_valid", frame_id is not None))
        try:
            frame_int = int(frame_id) if frame_id is not None else None
        except (TypeError, ValueError):
            frame_int = None
        if not video_id or not mapped or frame_int is None or frame_int < 0:
            continue
        key = (video_id, frame_int)
        if key in seen:
            continue
        seen.add(key)
        rows.append(key)
        if len(rows) >= max_rows:
            break
    return rows


def _write_kis_top100_file(query: str, mode: str, results: list[dict[str, Any]], query_no: int = 1, query_id: str | None = None) -> dict[str, Any]:
    """Persist rank-preserving KIS answers as headerless ``video_id,frame_id`` lines."""
    submission_rows = _kis_submission_rows(results, 100)
    if not submission_rows:
        raise ValueError("No mapped KIS answers are available to export")

    lines = [f"{video_id},{frame_id}" for video_id, frame_id in submission_rows]
    valid_input_rows = sum(
        1
        for row in results
        if row.get("video_id") and row.get("frame_mapping_valid", row.get("frame_id") is not None) and row.get("frame_id") is not None
    )
    skipped_unmapped = max(0, len(results) - valid_input_rows)

    ANSWER_DIR.mkdir(parents=True, exist_ok=True)
    filename = _official_submission_filename(query_no, "kis", query_id)
    path = ANSWER_DIR / filename
    tmp = ANSWER_DIR / f".{filename}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return {
        "ok": True,
        "task": "kis",
        "query_no": int(query_no),
        "query": query,
        "mode": mode,
        "count": len(lines),
        "skipped_unmapped": skipped_unmapped,
        "filename": filename,
        "path": str(path),
        "relative_path": f"answer/{filename}",
        "first_line": lines[0],
        "preview": lines[:3],
        "ui_build": KIS_EXPORT_BUILD,
    }


def _submission_export_lines(task: str, rows: list[dict[str, Any]]) -> list[str]:
    """Validate and format operator-selected Q&A/TRAKE submission rows.

    KIS has its own fresh Top-100 exporter because KIS ranking is produced
    directly by retrieval. Q&A and TRAKE are operator-reviewed workflows, so
    only explicitly selected/queued rows are exported here.
    """
    task_name = str(task or "").strip().lower()
    if task_name not in {"qa", "trake"}:
        raise ValueError(f"Unsupported export task: {task_name or '<empty>'}")

    output: list[str] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows[:100]:
        if not isinstance(row, dict):
            continue
        video_id = MediaResolver._vid(row.get("video_id"))
        if not video_id:
            continue

        if task_name == "qa":
            try:
                frame_id = int(row.get("frame_id"))
            except (TypeError, ValueError):
                continue
            if frame_id < 0:
                continue
            answer = str(row.get("answer") or "").replace("\r\n", "\n").replace("\r", "\n")
            if not answer.strip():
                continue
            if len(answer) > 100:
                raise ValueError(f"Q&A answer exceeds official 100-character limit ({len(answer)} chars)")
            key = (video_id, frame_id, answer)
            if key in seen:
                continue
            seen.add(key)
            # Official CSV guidance accepts normal CSV quoting and explicitly says
            # always quoting the Q&A answer field is the safest option. Escape
            # embedded double quotes by doubling them per RFC-style CSV rules.
            answer_csv = '"' + answer.replace('"', '""') + '"'
            output.append(f"{video_id},{frame_id},{answer_csv}")
        else:
            raw_frames = row.get("frame_ids")
            if not isinstance(raw_frames, list) or not raw_frames:
                continue
            frame_ids: list[int] = []
            valid = True
            for value in raw_frames:
                try:
                    frame_id = int(value)
                except (TypeError, ValueError):
                    valid = False
                    break
                if frame_id < 0:
                    valid = False
                    break
                frame_ids.append(frame_id)
            if not valid or not frame_ids:
                continue
            if any(b < a for a, b in zip(frame_ids, frame_ids[1:])):
                raise ValueError(f"TRAKE frame IDs are not in chronological order for {video_id}: {frame_ids}")
            key = (video_id, *frame_ids)
            if key in seen:
                continue
            seen.add(key)
            output.append(",".join([video_id, *(str(v) for v in frame_ids)]))

    return output


def _write_submission_export_file(task: str, rows: list[dict[str, Any]], query_no: int, query_id: str | None = None) -> dict[str, Any]:
    task_name = str(task or "").strip().lower()
    lines = _submission_export_lines(task_name, rows)
    if not lines:
        raise ValueError(f"No valid {task_name.upper()} submission rows are available to export")

    ANSWER_DIR.mkdir(parents=True, exist_ok=True)
    filename = _official_submission_filename(query_no, task_name, query_id)
    path = ANSWER_DIR / filename
    tmp = ANSWER_DIR / f".{filename}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return {
        "ok": True,
        "task": task_name,
        "query_no": int(query_no),
        "count": len(lines),
        "filename": filename,
        "path": str(path),
        "relative_path": f"answer/{filename}",
        "preview": lines[:3],
    }


def run_kis_job(job_id: str, request: SearchRequest) -> None:
    """Run KIS once, always retaining same-run Top-100 for official export."""
    jobs.patch(job_id, status="running", stage="KIS search")
    try:
        requested = int(request.result_limit)
        search_k = max(100, requested)
        if DEMO_MODE:
            time.sleep(0.35)
            full = demo_kis_payload(request.query, search_k)
            visible = demo_kis_payload(request.query, requested)
            visible["export_results"] = list(full.get("results") or [])[:100]
            visible["export_strategy"] = "same_run_top100"
            visible["mode"] = request.mode or "auto"
            result = visible
        else:
            pipeline = kis_runtime.ensure()
            payload = pipeline.search(
                request.query,
                top_k=search_k,
                search_mode=(request.mode or "auto"),
                include_debug_rankings=False,
            )
            result = normalize_kis_payload(payload, requested)
            full = normalize_kis_payload(payload, 100)
            result["export_results"] = list(full.get("results") or [])[:100]
            result["export_strategy"] = "same_run_top100"
        jobs.patch(job_id, status="done", stage="ready", result=result)
    except Exception as exc:
        jobs.patch(job_id, status="error", stage="failed", error=str(exc))


app = FastAPI(title="AIC2026 Retrieval Workstation", version="3.0-optimized")


@app.on_event("startup")
def _warm_competition_runtime() -> None:
    # Warm in the existing executor so HTTP startup is immediate. First real
    # KIS query then reuses the exact same SigLIP/index/text/PE objects.
    if not DEMO_MODE and os.getenv("AIC_WARMUP", "1").strip().lower() not in {"0", "false", "off", "no"}:
        executor.submit(kis_runtime.ensure)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "demo": DEMO_MODE,
        "engine_loaded": (shared_retrieval.engine is not None) or DEMO_MODE,
        "engine_loading": shared_retrieval.loading,
        "engine_error": shared_retrieval.error,
        "trake_loaded": runtime.loaded or DEMO_MODE,
        "kis_loaded": kis_runtime.loaded or DEMO_MODE,
        "kis_loading": kis_runtime.loading,
        "kis_error": kis_runtime.error,
        "kis_profile": KIS_PROFILE,
        "kis_temporal_kis_enabled": bool(
            getattr(getattr(kis_runtime.pipeline, "config", None), "use_temporal_kis", KIS_PROFILE != "fast")
        ),
        "shared_retrieval_loading": shared_retrieval.loading,
        "shared_retrieval_error": shared_retrieval.error,
        "runtime_status": (kis_runtime.pipeline.status() if kis_runtime.pipeline is not None else None),
        "kis_export_build": KIS_EXPORT_BUILD,
        "submission_export_build": SUBMISSION_EXPORT_BUILD,
        "qa_model": os.getenv("AIC_QA_MODEL", "gpt-5.6-sol"),
        "qa_reasoning": os.getenv("AIC_QA_REASONING", "medium"),
        "trake_decomposer_model": os.getenv("TRAKE_OPENAI_MODEL", "gpt-5.6-sol"),
        "trake_decomposer_reasoning": os.getenv("TRAKE_OPENAI_REASONING", "low"),
        "trake_vlm_model": os.getenv("TRAKE_VLM_MODEL", "gpt-5.6-sol"),
        "trake_vlm_reasoning_coarse": os.getenv("TRAKE_VLM_REASONING_COARSE", "low"),
        "trake_vlm_reasoning_refine": os.getenv("TRAKE_VLM_REASONING_REFINE", "medium"),
        "process_id": os.getpid(),
        "project_root": str(ROOT),
        "ui_dir": str(UI_DIR),
        "kis_html_path": str(UI_DIR / "kis.html"),
        "kis_js_path": str(UI_DIR / "kis.js"),
        "qa_html_path": str(UI_DIR / "qa.html"),
        "qa_js_path": str(UI_DIR / "qa.js"),
        "trake_html_path": str(UI_DIR / "index.html"),
        "trake_js_path": str(UI_DIR / "app.js"),
    }


@app.post("/api/search")
def search(request: SearchRequest) -> dict[str, Any]:
    query = request.query.strip()
    if not query:
        raise HTTPException(400, "Query is empty")
    request.query = query
    job_id = jobs.create(query, task="trake")
    executor.submit(run_trake_job, job_id, request)
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/kis/search")
def kis_search(request: SearchRequest) -> dict[str, Any]:
    query = request.query.strip()
    if not query:
        raise HTTPException(400, "Query is empty")
    request.query = query
    job_id = jobs.create(query, task="kis")
    executor.submit(run_kis_job, job_id, request)
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/kis/export-top100")
def kis_export_top100(request: KISExportRequest) -> dict[str, Any]:
    query = request.query.strip()
    if not query:
        raise HTTPException(400, "Query is empty")
    mode = request.mode.strip().lower() or "auto"
    if mode not in {"auto", "fast", "dual", "pe"}:
        raise HTTPException(400, f"Unsupported KIS mode: {mode}")
    job = jobs.latest_done(task="kis", query=query, mode=mode)
    if not job and DEMO_MODE:
        demo = demo_kis_payload(query, 100)
        job = {"id": "demo", "result": {**demo, "export_results": list(demo.get("results") or [])[:100]}}
    if not job:
        raise HTTPException(409, "Run KIS Search first. Official export uses the exact same-run ranking and never reruns retrieval.")
    result_payload = job.get("result") or {}
    ranked = result_payload.get("export_results") or result_payload.get("results") or []
    visible = result_payload.get("results") or []
    if visible and ranked and str(visible[0].get("video_id")) != str(ranked[0].get("video_id")):
        raise HTTPException(500, "KIS export invariant failed: exported Top-1 differs from visible Top-1")
    try:
        result = _write_kis_top100_file(query, mode, ranked, query_no=request.query_no, query_id=request.query_id)
        result["strategy"] = "same_run_top100"
        result["source_job_id"] = job.get("id")
        result["visible_top_video"] = visible[0].get("video_id") if visible else None
        result["export_top_video"] = ranked[0].get("video_id") if ranked else None
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/submission/export")
def submission_export(request: SubmissionExportRequest) -> dict[str, Any]:
    try:
        return _write_submission_export_file(request.task, request.rows, request.query_no, request.query_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/qa/export-top100")
def qa_export_top100(request: QATop100ExportRequest) -> dict[str, Any]:
    event_description = request.event_description.strip()
    question = request.question.strip()
    answer = request.answer
    mode = request.mode.strip().lower() or "auto"
    if not event_description:
        raise HTTPException(400, "Event description is empty")
    if not question:
        raise HTTPException(400, "Question is empty")
    if not answer.strip():
        raise HTTPException(400, "Answer is empty")
    if mode not in {"auto", "fast", "dual", "pe"}:
        raise HTTPException(400, f"Unsupported Q&A mode: {mode}")
    snapshot = _get_qa_snapshot(event_description, question, mode)
    if not snapshot:
        raise HTTPException(409, "Run Find evidence first. Export intentionally does not rerun Q&A retrieval because a rerun can change ranking.")
    rows = []
    for item in snapshot.get("results") or []:
        if item.get("frame_id") is None or not bool(item.get("frame_mapping_valid", True)):
            continue
        rows.append({"video_id": item.get("video_id"), "frame_id": item.get("frame_id"), "answer": answer})
        if len(rows) >= 100:
            break
    try:
        result = _write_submission_export_file("qa", rows, request.query_no, request.query_id)
        result["strategy"] = "same_run_q_and_a_evidence_snapshot"
        result["requested"] = 100
        result["available_same_run"] = len(snapshot.get("results") or [])
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/trake/export-top100")
def trake_export_top100(request: TrakeTop100ExportRequest) -> dict[str, Any]:
    query = request.query.strip()
    mode = request.mode.strip().lower() or "deep"
    if not query:
        raise HTTPException(400, "Query is empty")
    if mode not in {"fast", "deep"}:
        raise HTTPException(400, f"Unsupported TRAKE mode: {mode}")

    # V9: bind export to the exact search job that produced the currently
    # rendered UI.  Falling back to latest_done(query, mode) is kept only for
    # backward compatibility with an older frontend.
    job = None
    if request.job_id:
        candidate = jobs.get(str(request.job_id).strip())
        if candidate is None:
            raise HTTPException(409, "Current TRAKE search job is no longer available. Run Search once, then Export without rerunning.")
        if str(candidate.get("task") or "") != "trake":
            raise HTTPException(409, "Current job is not a TRAKE search")
        if str(candidate.get("status") or "") != "done":
            raise HTTPException(409, "Current TRAKE search is not finished yet")
        job = candidate
    else:
        job = jobs.latest_done(task="trake", query=query, mode=mode)

    if not job:
        raise HTTPException(409, "Run TRAKE Search first. No CSV was written; any previously opened CSV is stale.")

    result_payload = job.get("result") or {}
    job_query = str(job.get("query") or "").strip()
    if job_query != query:
        raise HTTPException(409, "The visible query no longer matches the search job. Run Search again before Export.")
    job_mode = str(result_payload.get("mode") or mode).strip().lower()
    if job_mode and job_mode != mode:
        raise HTTPException(409, "The visible TRAKE mode no longer matches the search job. Run Search again before Export.")

    ranked = list(result_payload.get("export_results") or result_payload.get("results") or [])
    visible_backend = list(result_payload.get("results") or [])
    if not ranked:
        raise HTTPException(409, "The current TRAKE job contains no exportable ranked results")

    def _vid(value: Any) -> str:
        text = str(value or "").strip()
        return text[:-4] if text.lower().endswith(".mp4") else text

    event_count = len(result_payload.get("events") or [])
    if event_count <= 0 and visible_backend:
        event_count = len(visible_backend[0].get("sequence") or [])

    ranked_by_vid = {_vid(item.get("video_id")): item for item in ranked if _vid(item.get("video_id"))}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    # The browser prefix is the source of truth for what the operator is
    # actually looking at.  It also carries manual event-frame edits.
    for pos, raw in enumerate(request.visible_rows or [], start=1):
        vid = _vid(raw.get("video_id"))
        if not vid or vid in seen:
            continue
        if vid not in ranked_by_vid:
            raise HTTPException(409, f"Visible rank #{pos} ({vid}) does not belong to the current search job. Refresh/Search again before Export.")
        raw_frames = list(raw.get("frame_ids") or [])
        if event_count and len(raw_frames) != event_count:
            raise HTTPException(400, f"Visible rank #{pos} ({vid}) has {len(raw_frames)} frames but TRAKE requires {event_count}")
        frame_ids: list[int] = []
        for value in raw_frames:
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                raise HTTPException(400, f"Visible rank #{pos} ({vid}) contains a non-integer frame ID")
            if ivalue < 0:
                raise HTTPException(400, f"Visible rank #{pos} ({vid}) contains a negative frame ID")
            frame_ids.append(ivalue)
        if not frame_ids:
            raise HTTPException(400, f"Visible rank #{pos} ({vid}) has no valid original frame IDs")
        rows.append({"video_id": vid, "frame_ids": frame_ids})
        seen.add(vid)
        if len(rows) >= 100:
            break

    # If an older frontend did not provide a visible prefix, preserve the
    # backend's exact final visible order before the same-run tail.
    if not rows:
        for item in visible_backend:
            vid = _vid(item.get("video_id"))
            if not vid or vid in seen:
                continue
            frame_ids = []
            valid = True
            for frame in item.get("sequence") or []:
                value = frame.get("frame_id")
                if value is None or not bool(frame.get("frame_mapping_valid", True)):
                    valid = False
                    break
                try:
                    ivalue = int(value)
                except (TypeError, ValueError):
                    valid = False
                    break
                if ivalue < 0:
                    valid = False
                    break
                frame_ids.append(ivalue)
            if valid and frame_ids:
                rows.append({"video_id": vid, "frame_ids": frame_ids})
                seen.add(vid)

    # Append only the hidden same-run tail.  Never rerun decomposition/VLM.
    for item in ranked:
        if len(rows) >= 100:
            break
        vid = _vid(item.get("video_id"))
        if not vid or vid in seen:
            continue
        frame_ids = []
        valid = True
        for frame in item.get("sequence") or []:
            value = frame.get("frame_id")
            if value is None or not bool(frame.get("frame_mapping_valid", True)):
                valid = False
                break
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                valid = False
                break
            if ivalue < 0:
                valid = False
                break
            frame_ids.append(ivalue)
        if not valid or not frame_ids:
            continue
        if event_count and len(frame_ids) != event_count:
            continue
        rows.append({"video_id": vid, "frame_ids": frame_ids})
        seen.add(vid)

    try:
        result = _write_submission_export_file("trake", rows, request.query_no, request.query_id)
        result["strategy"] = "exact_job_exact_ui_prefix_plus_same_run_tail"
        result["requested"] = 100
        result["available_same_run"] = len(ranked)
        result["source_job_id"] = job.get("id")
        result["ui_prefix_count"] = len(request.visible_rows or [])
        visible_top = _vid((request.visible_rows or [{}])[0].get("video_id")) if request.visible_rows else _vid((visible_backend or [{}])[0].get("video_id"))
        result["visible_top_video"] = visible_top or None
        result["export_top_video"] = rows[0].get("video_id") if rows else None
        if result["visible_top_video"] != result["export_top_video"]:
            raise RuntimeError(f"Export invariant failed: UI={result['visible_top_video']} export={result['export_top_video']}")
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/kis/similar")
def kis_similar(request: SimilarRequest) -> dict[str, Any]:
    try:
        if DEMO_MODE:
            # Demo uses the same visual payload shape; source identity is surfaced
            # so the frontend can exercise the complete interaction workflow.
            result = demo_kis_payload(
                f"SIMILAR {request.video_id}/{request.keyframe_id}",
                request.result_limit,
            )
            result["task"] = "image_similarity"
            result["mode"] = request.mode
            return result
        pipeline = kis_runtime.ensure()
        payload = pipeline.search_similar(
            request.video_id,
            request.keyframe_id,
            top_k=request.result_limit,
            mode=request.mode,
        )
        return normalize_kis_payload(payload, request.result_limit)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/qa/evidence")
def qa_evidence(request: QAEvidenceRequest) -> dict[str, Any]:
    event_description = request.event_description.strip()
    question = request.question.strip()
    if not event_description:
        raise HTTPException(400, "Event description is empty")
    if not question:
        raise HTTPException(400, "Question is empty")
    try:
        requested = int(request.result_limit)
        search_k = max(100, requested)
        if DEMO_MODE:
            full = demo_kis_payload(event_description, search_k)
            full["task"] = "qa_evidence"
            full["event_description"] = event_description
            full["question"] = question
            full["candidate_videos"] = [{"video_id": "L26_V406", "video_rank": 1, "first_rank": 1, "hits": 4}]
            full["text_evidence"] = [{
                "modality": "asr", "rank": 1, "video_id": "L26_V406",
                "keyframe_id": "084", "text": "Demo speech evidence for the question.",
                "timestamp_seconds": 63.0, "start_sec": 61.5, "end_sec": 64.5,
            }]
            _remember_qa_snapshot(event_description, question, (request.mode or "auto"), full)
            visible = dict(full)
            visible["results"] = list(full.get("results") or [])[:requested]
            return visible
        qa = qa_runtime.ensure()
        payload = qa.collect_evidence(
            event_description,
            question,
            top_k=search_k,
            search_mode=(request.mode or "auto"),
        )
        normalized_full = normalize_kis_payload(
            {
                "task": "qa_evidence",
                "query_original": payload.get("event_description"),
                "search_mode": payload.get("search_mode"),
                "results": payload.get("results") or [],
                "timing_seconds": payload.get("timing_seconds") or {},
                "diagnostics": payload.get("diagnostics") or {},
                "config": {},
            },
            100,
        )
        normalized_full["event_description"] = payload.get("event_description")
        normalized_full["question"] = payload.get("question")
        normalized_full["retrieval_query"] = payload.get("retrieval_query")
        normalized_full["candidate_videos"] = payload.get("candidate_videos") or []
        normalized_full["text_evidence"] = payload.get("text_evidence") or []
        _remember_qa_snapshot(event_description, question, (request.mode or "auto"), normalized_full)
        visible = dict(normalized_full)
        visible["results"] = list(normalized_full.get("results") or [])[:requested]
        return visible
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/qa/answer")
def qa_answer(request: QAAnswerRequest) -> dict[str, Any]:
    event_description = request.event_description.strip()
    question = request.question.strip()
    if not event_description:
        raise HTTPException(400, "Event description is empty")
    if not question:
        raise HTTPException(400, "Question is empty")
    if DEMO_MODE:
        first = request.candidates[0] if request.candidates else {}
        return {
            "answer": "Demo answer - switch off AIC_UI_DEMO for real VLM Q&A.",
            "confidence": 0.75,
            "best_image_id": "I01" if first else None,
            "evidence": ["I01", "T01"] if first else ["T01"],
            "justification": "Demo localized visual and ASR evidence agree.",
            "submission": ({
                "video_id": first.get("video_id"),
                "keyframe_id": first.get("keyframe_id"),
                "frame_id": first.get("frame_id"),
                "timestamp_seconds": first.get("timestamp_seconds"),
                "answer": "Demo answer - switch off AIC_UI_DEMO for real VLM Q&A.",
                "evidence_id": "I01",
            } if first else None),
            "model": "demo",
            "visual_candidates_sent": min(8, len(request.candidates)),
            "text_evidence_sent": len(request.text_evidence),
        }
    try:
        qa = qa_runtime.ensure()
        return qa.answer(
            event_description,
            question,
            candidates=request.candidates,
            text_evidence=request.text_evidence,
            image_resolver=media.keyframe_path,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict[str, Any]:
    value = jobs.get(job_id)
    if value is None:
        raise HTTPException(404, "Unknown job")
    return value


@app.get("/api/keyframe/{video_id}/{keyframe_id}")
def keyframe(video_id: str, keyframe_id: str):
    path = media.keyframe_path(video_id, keyframe_id)
    if path is None:
        raise HTTPException(404, "Keyframe not found")
    return FileResponse(path)


@app.get("/api/video/{video_id}")
def video(video_id: str):
    path = media.video_path(video_id)
    if path is None:
        raise HTTPException(404, "Video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/neighbors/{video_id}/{keyframe_id}")
def neighbors(video_id: str, keyframe_id: str, radius: int = Query(default=6, ge=1, le=30)) -> dict[str, Any]:
    return {"frames": media.neighbors(video_id, keyframe_id, radius)}


@app.get("/api/demo/keyframe/{video_id}/{keyframe_id}")
def demo_keyframe(video_id: str, keyframe_id: str, event: str = "E"):
    safe_vid = html.escape(video_id)
    safe_kid = html.escape(keyframe_id)
    safe_event = html.escape(event)
    hue = sum(ord(c) for c in video_id + keyframe_id) % 360
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">
<defs><linearGradient id="g" x1="0" x2="1"><stop stop-color="hsl({hue} 52% 22%)"/><stop offset="1" stop-color="hsl({(hue+45)%360} 58% 38%)"/></linearGradient></defs>
<rect width="640" height="360" fill="url(#g)"/>
<rect x="18" y="18" width="112" height="42" rx="8" fill="rgba(0,0,0,.58)"/>
<text x="34" y="47" font-family="Arial" font-size="25" font-weight="700" fill="white">{safe_event}</text>
<text x="32" y="285" font-family="Arial" font-size="34" font-weight="700" fill="white">{safe_vid}</text>
<text x="32" y="326" font-family="Arial" font-size="22" fill="rgba(255,255,255,.82)">KF {safe_kid} · demo preview</text>
</svg>'''
    return HTMLResponse(svg, media_type="image/svg+xml")


if UI_DIR.exists():
    app.mount("/assets", StaticFiles(directory=UI_DIR), name="ui-assets")


def _serve_task_page_with_export_hotfix(path: Path, task: str) -> HTMLResponse:
    if not path.exists():
        raise HTTPException(404, f"{path.name} missing")
    html = path.read_text(encoding="utf-8")
    marker = f'<script src="/assets/task_export_hotfix.js?v={SUBMISSION_EXPORT_BUILD}&task={task}"></script>'
    if marker not in html:
        if "</body>" in html:
            html = html.replace("</body>", marker + "\n</body>", 1)
        else:
            html += marker
    return HTMLResponse(
        html,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-AIC-Submission-Export-Build": SUBMISSION_EXPORT_BUILD,
        },
    )


@app.get("/qa")
def qa_page():
    return _serve_task_page_with_export_hotfix(UI_DIR / "qa.html", "qa")


@app.get("/kis")
def kis_page():
    path = UI_DIR / "kis.html"
    if not path.exists():
        raise HTTPException(404, "ui/kis.html missing")
    # Local competition UI changes frequently; never let a stale HTML shell
    # keep pointing at an older JS/CSS build. Asset URLs are versioned too.
    return FileResponse(
        path,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-AIC-KIS-Build": KIS_EXPORT_BUILD,
        },
    )


@app.get("/")
def index():
    return _serve_task_page_with_export_hotfix(UI_DIR / "index.html", "trake")
