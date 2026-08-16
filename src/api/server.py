from __future__ import annotations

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
DEMO_MODE = os.getenv("AIC_UI_DEMO", "0").strip().lower() in {"1", "true", "yes", "on"}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    result_limit: int = Field(default=30, ge=1, le=100)


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, query: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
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


class Runtime:
    """Keep the heavy TRAKE engine alive between searches."""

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

                self.pipeline = TrakePipeline()
                self.loaded = True
                return self.pipeline
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.loading = False


runtime = Runtime()
jobs = JobStore()
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trake-ui")


class MediaResolver:
    def __init__(self) -> None:
        self._metadata: dict[tuple[str, str], dict[str, Any]] | None = None
        self._neighbors: dict[str, list[dict[str, Any]]] | None = None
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

    def metadata(self, video_id: str, keyframe_id: str) -> dict[str, Any]:
        self._load_metadata()
        assert self._metadata is not None
        return dict(self._metadata.get((self._vid(video_id), self._kid(keyframe_id)), {}))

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
        self._load_metadata()
        assert self._neighbors is not None
        vid = self._vid(video_id)
        kid = self._kid(keyframe_id)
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
                "frame_id": files[i].stem,
                "timestamp_seconds": None,
            }
            for i in range(lo, hi)
        ]

    def _frame_info(self, vid: str, row: dict[str, Any]) -> dict[str, Any]:
        kid = self._kid(row.get("keyframe_id"))
        frame_id = (
            row.get("frame_id")
            or row.get("frame_index")
            or row.get("original_frame")
            or row.get("frame_idx")
            or kid
        )
        ts = row.get("timestamp_seconds", row.get("timestamp", row.get("time")))
        try:
            ts = float(ts) if ts is not None else None
        except Exception:
            ts = None
        return {
            "video_id": vid,
            "keyframe_id": kid,
            "frame_id": str(frame_id),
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
            info.update(
                {
                    "event_id": frame.get("event_id"),
                    "semantic_score": frame.get("semantic_score"),
                    "local_position": frame.get("local_position"),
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
                "sequence": seq,
                "video_url": f"/api/video/{vid}",
            }
        )
    return {
        "query": payload.get("query"),
        "version": payload.get("version"),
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


def run_job(job_id: str, request: SearchRequest) -> None:
    jobs.patch(job_id, status="running", stage="TRAKE search")
    try:
        if DEMO_MODE:
            time.sleep(0.7)
            result = demo_payload(request.query, request.result_limit)
        else:
            pipeline = runtime.ensure()
            payload = pipeline.run(request.query)
            result = normalize_payload(payload, request.result_limit)
        jobs.patch(job_id, status="done", stage="ready", result=result)
    except Exception as exc:
        jobs.patch(job_id, status="error", stage="failed", error=str(exc))


app = FastAPI(title="AIC2026 TRAKE Workstation", version="1.0")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "demo": DEMO_MODE,
        "engine_loaded": runtime.loaded or DEMO_MODE,
        "engine_loading": runtime.loading,
        "engine_error": runtime.error,
    }


@app.post("/api/search")
def search(request: SearchRequest) -> dict[str, Any]:
    query = request.query.strip()
    if not query:
        raise HTTPException(400, "Query is empty")
    request.query = query
    job_id = jobs.create(query)
    executor.submit(run_job, job_id, request)
    return {"job_id": job_id, "status": "queued"}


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


@app.get("/")
def index():
    path = UI_DIR / "index.html"
    if not path.exists():
        raise HTTPException(404, "ui/index.html missing")
    return FileResponse(path)
