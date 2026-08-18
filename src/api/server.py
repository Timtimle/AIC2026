from __future__ import annotations

import csv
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
KEYFRAMES_DIR = DATA_DIR / "keyframes"
VIDEOS_DIR = DATA_DIR / "videos"
META_PATH = DATA_DIR / "index_siglip2" / "metadata.jsonl"
MAPPING_DIR = DATA_DIR / "mapping" / "map-keyframes"
KIS_PROFILE = os.getenv("AIC_KIS_PROFILE", "competition").strip().lower() or "competition"
DEMO_MODE = os.getenv("AIC_UI_DEMO", "0").strip().lower() in {"1", "true", "yes", "on"}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    result_limit: int = Field(default=30, ge=1, le=100)
    # KIS: fast|auto|dual|pe. TRAKE: fast|deep. None selects task default.
    mode: str | None = None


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
# A single operator normally submits one live query at a time. Two workers let
# KIS and TRAKE remain independent without spawning many copies of heavy models.
executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aic-ui")


class MediaResolver:
    def __init__(self) -> None:
        self._metadata: dict[tuple[str, str], dict[str, Any]] | None = None
        self._neighbors: dict[str, list[dict[str, Any]]] | None = None
        self._mapping_cache: dict[str, dict[str, dict[str, Any]]] = {}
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

    def video_path(self, video_id: str) -> Path | None:
        vid = self._vid(video_id)
        for ext in (".mp4", ".webm", ".mkv"):
            path = VIDEOS_DIR / f"{vid}{ext}"
            if path.exists():
                return path.resolve()
        return None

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


def normalize_payload(payload: dict[str, Any], result_limit: int) -> dict[str, Any]:
    decomp = payload.get("decomposition") or {}
    events = decomp.get("events") or []
    out_results: list[dict[str, Any]] = []
    for rank, item in enumerate((payload.get("results") or [])[:result_limit], start=1):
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


def run_kis_job(job_id: str, request: SearchRequest) -> None:
    jobs.patch(job_id, status="running", stage="KIS search")
    try:
        if DEMO_MODE:
            time.sleep(0.35)
            result = demo_kis_payload(request.query, request.result_limit)
        else:
            pipeline = kis_runtime.ensure()
            payload = pipeline.search(
                request.query,
                top_k=request.result_limit,
                search_mode=(request.mode or "auto"),
                include_debug_rankings=False,
            )
            result = normalize_kis_payload(payload, request.result_limit)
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
        "shared_retrieval_loading": shared_retrieval.loading,
        "shared_retrieval_error": shared_retrieval.error,
        "runtime_status": (kis_runtime.pipeline.status() if kis_runtime.pipeline is not None else None),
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
        if DEMO_MODE:
            base = demo_kis_payload(event_description, request.result_limit)
            base["task"] = "qa_evidence"
            base["event_description"] = event_description
            base["question"] = question
            base["candidate_videos"] = [
                {"video_id": "L26_V406", "video_rank": 1, "first_rank": 1, "hits": 4}
            ]
            base["text_evidence"] = [
                {
                    "modality": "asr", "rank": 1, "video_id": "L26_V406",
                    "keyframe_id": "084", "text": "Demo speech evidence for the question.",
                    "timestamp_seconds": 63.0, "start_sec": 61.5, "end_sec": 64.5,
                }
            ]
            return base
        qa = qa_runtime.ensure()
        payload = qa.collect_evidence(
            event_description,
            question,
            top_k=request.result_limit,
            search_mode=(request.mode or "auto"),
        )
        normalized = normalize_kis_payload(
            {
                "task": "qa_evidence",
                "query_original": payload.get("event_description"),
                "search_mode": payload.get("search_mode"),
                "results": payload.get("results") or [],
                "timing_seconds": payload.get("timing_seconds") or {},
                "diagnostics": payload.get("diagnostics") or {},
                "config": {},
            },
            request.result_limit,
        )
        normalized["event_description"] = payload.get("event_description")
        normalized["question"] = payload.get("question")
        normalized["retrieval_query"] = payload.get("retrieval_query")
        normalized["candidate_videos"] = payload.get("candidate_videos") or []
        normalized["text_evidence"] = payload.get("text_evidence") or []
        return normalized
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


@app.get("/qa")
def qa_page():
    path = UI_DIR / "qa.html"
    if not path.exists():
        raise HTTPException(404, "ui/qa.html missing")
    return FileResponse(path)


@app.get("/kis")
def kis_page():
    path = UI_DIR / "kis.html"
    if not path.exists():
        raise HTTPException(404, "ui/kis.html missing")
    return FileResponse(path)


@app.get("/")
def index():
    path = UI_DIR / "index.html"
    if not path.exists():
        raise HTTPException(404, "ui/index.html missing")
    return FileResponse(path)
