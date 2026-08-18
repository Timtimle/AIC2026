from __future__ import annotations

import csv
import json
import threading
from pathlib import Path
from typing import Any


def normalize_video_id(value: Any) -> str:
    text = str(value or "").strip()
    return text[:-4] if text.lower().endswith(".mp4") else text


def normalize_keyframe_id(value: Any) -> str:
    text = str(value or "").strip()
    try:
        return f"{int(text):03d}"
    except Exception:
        return text


class FrameMappingResolver:
    """Canonical AIC keyframe -> original frame/timestamp resolver.

    The supplied AIC mapping CSV schema is:
        n, pts_time, fps, frame_idx

    `n` is the 1-based keyframe number used by the keyframe filenames while
    `frame_idx` is the original video frame. These IDs must never be conflated.
    """

    def __init__(
        self,
        project_root: Path,
        metadata: list[dict[str, Any]],
        mapping_dir: str = "data/mapping/map-keyframes",
        media_info_dir: str = "data/metadata/media-info",
        preload_mapping: bool = False,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.mapping_dir = self._resolve(mapping_dir)
        self.media_info_dir = self._resolve(media_info_dir)
        self.metadata_rows = metadata
        self._mapping_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._media_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

        self.by_pair: dict[tuple[str, str], int] = {}
        self.by_video: dict[str, list[int]] = {}
        for fallback_index, row in enumerate(metadata):
            video_id = normalize_video_id(row.get("video_id"))
            keyframe_id = normalize_keyframe_id(row.get("keyframe_id"))
            if not video_id or not keyframe_id:
                continue
            index = int(row.get("index", row.get("row", fallback_index)) or fallback_index)
            # Metadata is aligned to feature row, so fallback_index is canonical
            # when an external 'row' is malformed/missing.
            if index < 0 or index >= len(metadata):
                index = fallback_index
            self.by_pair[(video_id, keyframe_id)] = index
            self.by_video.setdefault(video_id, []).append(index)

        for indices in self.by_video.values():
            indices.sort(
                key=lambda idx: self._keyframe_sort_key(
                    normalize_keyframe_id(self.metadata_rows[idx].get("keyframe_id"))
                )
            )

        if preload_mapping and self.mapping_dir.exists():
            self.preload_all_mappings()

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    @staticmethod
    def _keyframe_sort_key(value: str) -> tuple[int, str]:
        try:
            return int(value), value
        except Exception:
            return 10**12, value

    def _mapping_path(self, video_id: str) -> Path:
        return self.mapping_dir / f"{normalize_video_id(video_id)}.csv"

    def _load_mapping(self, video_id: str) -> dict[str, dict[str, Any]]:
        video_id = normalize_video_id(video_id)
        cached = self._mapping_cache.get(video_id)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._mapping_cache.get(video_id)
            if cached is not None:
                return cached

            rows: dict[str, dict[str, Any]] = {}
            path = self._mapping_path(video_id)
            if path.exists():
                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for raw in reader:
                        try:
                            n = int(float(str(raw.get("n", "")).strip()))
                        except Exception:
                            continue
                        try:
                            frame_id = int(float(str(raw.get("frame_idx", "")).strip()))
                        except Exception:
                            frame_id = None
                        try:
                            timestamp = float(str(raw.get("pts_time", "")).strip())
                        except Exception:
                            timestamp = None
                        try:
                            fps = float(str(raw.get("fps", "")).strip())
                        except Exception:
                            fps = None
                        kid = f"{n:03d}"
                        rows[kid] = {
                            "video_id": video_id,
                            "keyframe_id": kid,
                            "frame_id": frame_id,
                            "timestamp_seconds": timestamp,
                            "fps": fps,
                            "mapping_source": str(path),
                        }
            self._mapping_cache[video_id] = rows
            return rows

    def preload_all_mappings(self) -> dict[str, int]:
        """Load each video's tiny mapping CSV once so hot searches do zero mapping I/O."""
        loaded = 0
        rows = 0
        for video_id in self.by_video:
            value = self._load_mapping(video_id)
            if value:
                loaded += 1
                rows += len(value)
        return {"videos": loaded, "rows": rows}

    def media_info(self, video_id: str) -> dict[str, Any]:
        video_id = normalize_video_id(video_id)
        if video_id in self._media_cache:
            return dict(self._media_cache[video_id])
        path = self.media_info_dir / f"{video_id}.json"
        payload: dict[str, Any] = {}
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    payload = value
            except Exception:
                payload = {}
        self._media_cache[video_id] = payload
        return dict(payload)

    def resolve(self, video_id: Any, keyframe_id: Any) -> dict[str, Any]:
        vid = normalize_video_id(video_id)
        kid = normalize_keyframe_id(keyframe_id)
        return dict(self._load_mapping(vid).get(kid, {}))

    def enrich(self, row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        vid = normalize_video_id(item.get("video_id"))
        kid = normalize_keyframe_id(item.get("keyframe_id"))
        item["video_id"] = vid
        item["keyframe_id"] = kid

        mapped = self.resolve(vid, kid)
        if mapped:
            # Mapping CSV is the source of truth for the original frame.
            item["frame_id"] = mapped.get("frame_id")
            item["timestamp_seconds"] = mapped.get("timestamp_seconds")
            item["fps"] = mapped.get("fps")
            item["frame_mapping_valid"] = mapped.get("frame_id") is not None
        else:
            # Never silently substitute keyframe_id for original frame_id.
            item.setdefault("frame_id", None)
            item.setdefault("timestamp_seconds", None)
            item["frame_mapping_valid"] = item.get("frame_id") is not None
        return item

    def enrich_many(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.enrich(row) for row in rows]

    def metadata_index(self, video_id: Any, keyframe_id: Any) -> int | None:
        return self.by_pair.get(
            (normalize_video_id(video_id), normalize_keyframe_id(keyframe_id))
        )

    def neighbor_indices(self, frame_index: int, radius: int) -> list[int]:
        if frame_index < 0 or frame_index >= len(self.metadata_rows):
            return []
        row = self.metadata_rows[frame_index]
        vid = normalize_video_id(row.get("video_id"))
        indices = self.by_video.get(vid, [])
        if not indices:
            return []
        try:
            center = indices.index(frame_index)
        except ValueError:
            return []
        lo = max(0, center - max(0, int(radius)))
        hi = min(len(indices), center + max(0, int(radius)) + 1)
        return indices[lo:hi]
