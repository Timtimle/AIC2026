from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from .config import RetrievalConfig
from .siglip import SigLIPBackend


class ObjectIndex:
    """Compact side index for detector-aware presence and count reranking."""

    def __init__(self, config: RetrievalConfig, siglip: SigLIPBackend):
        self.config = config
        self.siglip = siglip
        self.ready = False

        self.offsets = None
        self.class_ids = None
        self.scores = None
        self.boxes = None
        self.classes: list[dict[str, Any]] = []
        self.entity_names: list[str] = []

        self._class_text_features: np.ndarray | None = None
        self._exact_name_to_ids: dict[str, list[int]] | None = None
        self._load()

    def _load(self) -> None:
        paths = [
            self.config.object_offsets_path,
            self.config.object_class_ids_path,
            self.config.object_scores_path,
            self.config.object_boxes_path,
            self.config.object_classes_path,
        ]
        missing = [path for path in paths if not path.exists()]
        if missing:
            print("\nWARNING: object index not found; object reranking is disabled.")
            for path in missing:
                print("  missing:", path)
            return

        print("\nLoading object side index...")
        self.offsets = np.load(self.config.object_offsets_path, mmap_mode="r")
        self.class_ids = np.load(self.config.object_class_ids_path, mmap_mode="r")
        self.scores = np.load(self.config.object_scores_path, mmap_mode="r")
        self.boxes = np.load(self.config.object_boxes_path, mmap_mode="r")
        self.classes = json.loads(
            self.config.object_classes_path.read_text(encoding="utf-8")
        )

        if len(self.offsets) != len(self.siglip.metadata) + 1:
            raise RuntimeError(
                f"Object offsets length {len(self.offsets)} != "
                f"metadata+1 {len(self.siglip.metadata)+1}"
            )
        if not (len(self.class_ids) == len(self.scores) == len(self.boxes)):
            raise RuntimeError("Object index arrays have inconsistent lengths")

        self.entity_names = [str(row["entity"]).strip() for row in self.classes]
        self.ready = True
        print(
            f"Object index ready: {len(self.classes):,} classes, "
            f"{len(self.class_ids):,} detections, "
            f"{len(self.siglip.metadata):,} frames"
        )

    @staticmethod
    def _normalized_name(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))

    def _prepare_class_lookup(self) -> None:
        if not self.ready:
            return

        if self._exact_name_to_ids is None:
            lookup: dict[str, list[int]] = {}
            for class_id, entity in enumerate(self.entity_names):
                lookup.setdefault(self._normalized_name(entity), []).append(class_id)
            self._exact_name_to_ids = lookup

        if self._class_text_features is not None or not self.entity_names:
            return

        cache_path = (
            self.config.object_index_dir / "class_text_features_siglip2.npy"
        )
        if cache_path.exists():
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == len(self.entity_names):
                self._class_text_features = cached.astype(np.float32, copy=False)
                return

        print("Encoding object class names with SigLIP2 (one-time cache)...")
        batches: list[np.ndarray] = []
        batch_size = 128
        for start in range(0, len(self.entity_names), batch_size):
            batches.append(
                self.siglip.encode_texts(self.entity_names[start : start + batch_size])
            )
        self._class_text_features = np.concatenate(batches, axis=0).astype(np.float32)
        np.save(cache_path, self._class_text_features.astype(np.float16))
        print("Saved object class text cache:", cache_path)

    def resolve_constraint_classes(self, label: str) -> list[dict[str, Any]]:
        if not self.ready:
            return []
        self._prepare_class_lookup()
        assert self._exact_name_to_ids is not None
        assert self._class_text_features is not None

        normalized = self._normalized_name(label)
        exact_ids = self._exact_name_to_ids.get(normalized, [])
        if exact_ids:
            return [
                {
                    "class_id": int(class_id),
                    "entity": self.entity_names[class_id],
                    "similarity": 1.0,
                    "match_type": "exact",
                }
                for class_id in exact_ids
            ]

        query_vec = self.siglip.encode_texts([label])[0]
        sims = self._class_text_features @ query_vec
        k = min(self.config.object_class_top_k, len(sims))
        if k <= 0:
            return []
        ids = np.argpartition(sims, -k)[-k:]
        ids = ids[np.argsort(sims[ids])[::-1]]

        matches: list[dict[str, Any]] = []
        for class_id in ids:
            similarity = float(sims[class_id])
            if similarity < self.config.object_class_min_sim:
                continue
            matches.append(
                {
                    "class_id": int(class_id),
                    "entity": self.entity_names[int(class_id)],
                    "similarity": similarity,
                    "match_type": "semantic",
                }
            )
        return matches

    def build_query_plan(
        self,
        constraints: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not self.ready or not constraints:
            return []
        plan: list[dict[str, Any]] = []
        for constraint in constraints:
            matches = self.resolve_constraint_classes(constraint["label"])
            if not matches:
                continue
            item = dict(constraint)
            item["matches"] = matches
            plan.append(item)
        return plan

    def _cross_class_nms_count(
        self,
        frame_index: int,
        allowed_class_ids: set[int],
    ) -> tuple[int, float]:
        assert self.offsets is not None
        assert self.class_ids is not None
        assert self.scores is not None
        assert self.boxes is not None

        start = int(self.offsets[frame_index])
        end = int(self.offsets[frame_index + 1])
        if end <= start:
            return 0, 0.0

        ids = np.asarray(self.class_ids[start:end], dtype=np.int64)
        scores = np.asarray(self.scores[start:end], dtype=np.float32)
        boxes = np.asarray(self.boxes[start:end], dtype=np.float32)

        mask = np.fromiter(
            (int(class_id) in allowed_class_ids for class_id in ids),
            dtype=bool,
            count=len(ids),
        )
        mask &= scores >= self.config.object_query_min_score
        if not np.any(mask):
            return 0, 0.0

        scores = scores[mask]
        boxes = boxes[mask]
        order = np.argsort(scores)[::-1]
        kept: list[int] = []

        while order.size > 0:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break
            rest = order[1:]

            box = boxes[current]
            y1 = np.maximum(box[0], boxes[rest, 0])
            x1 = np.maximum(box[1], boxes[rest, 1])
            y2 = np.minimum(box[2], boxes[rest, 2])
            x2 = np.minimum(box[3], boxes[rest, 3])
            height = np.maximum(0.0, y2 - y1)
            width = np.maximum(0.0, x2 - x1)
            inter = height * width
            area_a = max(0.0, float(box[2] - box[0])) * max(
                0.0, float(box[3] - box[1])
            )
            area_b = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
                0.0, boxes[rest, 3] - boxes[rest, 1]
            )
            union = area_a + area_b - inter
            ious = np.divide(
                inter,
                union,
                out=np.zeros_like(inter),
                where=union > 0,
            )
            order = rest[ious < self.config.object_cross_class_nms_iou]

        best_confidence = float(scores[kept[0]]) if kept else 0.0
        return len(kept), best_confidence

    @staticmethod
    def _constraint_match_score(
        detected_count: int,
        best_confidence: float,
        expected_count: int | None,
        mode: str,
    ) -> float:
        if mode == "presence" or expected_count is None:
            if detected_count > 0:
                return 0.45 + 0.55 * min(1.0, best_confidence)
            return -0.45

        expected = max(0, int(expected_count))
        if mode == "exact":
            diff = abs(detected_count - expected)
            if diff == 0:
                return 1.0
            if diff == 1:
                return 0.20
            return max(-1.0, -0.30 * diff)

        if mode == "min":
            if detected_count >= expected:
                return 1.0
            return max(-1.0, -0.45 * (expected - detected_count))

        if mode == "max":
            if detected_count <= expected:
                return 1.0
            return max(-1.0, -0.45 * (detected_count - expected))
        return 0.0

    def rerank(
        self,
        ranked_results: list[dict[str, Any]],
        object_plan: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not self.ready or not object_plan:
            output = []
            for result in ranked_results:
                item = result.copy()
                item["semantic_score"] = float(item["fusion_score"])
                item["object_score"] = 0.0
                item["object_factor"] = 1.0
                item["object_evidence"] = []
                item["final_score"] = float(item["fusion_score"])
                output.append(item)
            return output

        pool_size = min(self.config.object_candidate_pool, len(ranked_results))
        pool = ranked_results[:pool_size]
        reranked: list[dict[str, Any]] = []

        for result in pool:
            frame_index = int(result["index"])
            evidence: list[dict[str, Any]] = []
            match_scores: list[float] = []

            for constraint in object_plan:
                class_ids = {
                    int(match["class_id"]) for match in constraint["matches"]
                }
                detected_count, best_confidence = self._cross_class_nms_count(
                    frame_index, class_ids
                )
                match_score = self._constraint_match_score(
                    detected_count,
                    best_confidence,
                    constraint.get("count"),
                    constraint.get("count_mode", "presence"),
                )
                match_scores.append(match_score)
                evidence.append(
                    {
                        "label": constraint["label"],
                        "expected_count": constraint.get("count"),
                        "count_mode": constraint.get("count_mode", "presence"),
                        "detected_count": detected_count,
                        "best_confidence": best_confidence,
                        "match_score": match_score,
                    }
                )

            object_score = float(np.mean(match_scores)) if match_scores else 0.0
            factor = float(
                np.clip(
                    1.0 + self.config.object_rerank_strength * object_score,
                    self.config.object_factor_min,
                    self.config.object_factor_max,
                )
            )

            item = result.copy()
            item["semantic_score"] = float(result["fusion_score"])
            item["object_score"] = object_score
            item["object_factor"] = factor
            item["object_evidence"] = evidence
            item["final_score"] = float(result["fusion_score"]) * factor
            reranked.append(item)

        reranked.sort(
            key=lambda item: (
                item["final_score"],
                item.get("anchor_rank") is not None,
                item["semantic_score"],
            ),
            reverse=True,
        )

        if pool_size < len(ranked_results):
            for result in ranked_results[pool_size:]:
                item = result.copy()
                item["semantic_score"] = float(result["fusion_score"])
                item["object_score"] = 0.0
                item["object_factor"] = 1.0
                item["object_evidence"] = []
                item["final_score"] = float(result["fusion_score"])
                reranked.append(item)
        return reranked
