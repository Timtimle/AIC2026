from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20,
}

# Common wording in KIS queries mapped to OpenImages-style entities.
_ALIASES = {
    "people": "Person", "person": "Person",
    "man": "Man", "men": "Man", "woman": "Woman", "women": "Woman",
    "boy": "Boy", "girl": "Girl",
    "bike": "Bicycle", "bikes": "Bicycle", "bicycle": "Bicycle", "bicycles": "Bicycle",
    "motorbike": "Motorcycle", "motorbikes": "Motorcycle",
    "motorcycle": "Motorcycle", "motorcycles": "Motorcycle",
    "cellphone": "Mobile phone", "cell phone": "Mobile phone",
    "smartphone": "Mobile phone", "mobile phone": "Mobile phone",
    "car": "Car", "cars": "Car", "automobile": "Car",
    "truck": "Truck", "bus": "Bus", "train": "Train", "boat": "Boat",
    "dog": "Dog", "cat": "Cat", "horse": "Horse", "bird": "Bird",
    "chair": "Chair", "table": "Table", "bottle": "Bottle", "cup": "Cup",
    "knife": "Knife", "fork": "Fork", "spoon": "Spoon",
    "laptop": "Laptop", "computer": "Computer keyboard", "television": "Television",
}


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").casefold()))


@dataclass(slots=True)
class ObjectConstraint:
    label: str
    class_id: int
    count: int | None = None
    count_mode: str = "presence"
    source_phrase: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "class_id": self.class_id,
            "count": self.count,
            "count_mode": self.count_mode,
            "source_phrase": self.source_phrase,
        }


class ObjectRetrievalBranch:
    """Fast detector-index rescue branch.

    It never hard-filters semantic results. It creates a separate ranked list
    that is fused with low-weight RRF, so detector mistakes cannot erase a
    strong visual candidate.
    """

    def __init__(
        self,
        project_root: Path,
        metadata: list[dict[str, Any]],
        *,
        min_score: float = 0.20,
        max_constraints: int = 4,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        root = self.project_root / "data" / "index_objects"
        self.ready = False
        self.min_score = float(min_score)
        self.max_constraints = max(1, int(max_constraints))
        self.metadata = metadata
        self.offsets = self.class_ids = self.scores = None
        self.classes: list[dict[str, Any]] = []
        self.name_to_id: dict[str, int] = {}
        self.posting_class_offsets = None
        self.posting_frames = None
        self.posting_scores = None
        self.posting_counts = None
        self.postings_ready = False
        self.postings_info: dict[str, Any] = {}

        required = [
            root / "offsets.npy",
            root / "class_ids.npy",
            root / "scores.npy",
            root / "classes.json",
        ]
        if not all(path.exists() for path in required):
            return

        self.offsets = np.load(required[0], mmap_mode="r")
        self.class_ids = np.load(required[1], mmap_mode="r")
        self.scores = np.load(required[2], mmap_mode="r")
        self.classes = json.loads(required[3].read_text(encoding="utf-8"))
        if len(self.offsets) != len(metadata) + 1:
            return

        for row in self.classes:
            entity = str(row.get("entity", "")).strip()
            class_id = int(row.get("class_id", -1))
            if entity and class_id >= 0:
                self.name_to_id[_norm(entity)] = class_id

        postings = root / "postings"
        info_path = postings / "model_info.json"
        try:
            if info_path.exists():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if (
                    int(info.get("frames", -1)) == len(metadata)
                    and abs(float(info.get("min_score", -1.0)) - self.min_score) <= 1e-6
                ):
                    self.posting_class_offsets = np.load(postings / "class_offsets.npy", mmap_mode="r")
                    self.posting_frames = np.load(postings / "frame_ids.npy", mmap_mode="r")
                    self.posting_scores = np.load(postings / "max_scores.npy", mmap_mode="r")
                    self.posting_counts = np.load(postings / "counts.npy", mmap_mode="r")
                    self.postings_info = info
                    self.postings_ready = True
        except Exception:
            self.postings_ready = False
        self.ready = True

    def _count_before(self, normalized: str, phrase: str) -> int | None:
        # Numeric or number-word within at most two words before the entity.
        pattern = rf"(?:\b(\d+)\b|\b({'|'.join(_NUMBER_WORDS)})\b)(?:\s+\w+){{0,2}}\s+{re.escape(phrase)}\b"
        match = re.search(pattern, normalized)
        if not match:
            return None
        if match.group(1):
            return int(match.group(1))
        return _NUMBER_WORDS.get(match.group(2))

    def extract_constraints(self, text: str) -> list[ObjectConstraint]:
        if not self.ready:
            return []
        normalized = _norm(text)
        if not normalized:
            return []

        phrase_to_entity: dict[str, str] = dict(_ALIASES)
        # Exact detector names are useful too, but ignore very generic one-word
        # categories that create noise unless explicitly common in queries.
        for norm_name, class_id in self.name_to_id.items():
            if len(norm_name) >= 4:
                phrase_to_entity.setdefault(norm_name, self.classes[class_id]["entity"])

        found: list[tuple[int, str, str]] = []
        for phrase, entity in phrase_to_entity.items():
            match = re.search(rf"\b{re.escape(_norm(phrase))}\b", normalized)
            if match:
                found.append((len(phrase.split()), phrase, str(entity)))
        found.sort(reverse=True)

        constraints: list[ObjectConstraint] = []
        used_entities: set[str] = set()
        for _, phrase, entity in found:
            norm_entity = _norm(entity)
            if norm_entity in used_entities:
                continue
            class_id = self.name_to_id.get(norm_entity)
            if class_id is None:
                continue
            count = self._count_before(normalized, _norm(phrase))
            constraints.append(
                ObjectConstraint(
                    label=entity,
                    class_id=int(class_id),
                    count=count,
                    count_mode="exact" if count is not None else "presence",
                    source_phrase=phrase,
                )
            )
            used_entities.add(norm_entity)
            if len(constraints) >= self.max_constraints:
                break
        return constraints

    def _constraint_vector(self, constraint: ObjectConstraint) -> np.ndarray:
        nframes = len(self.metadata)
        if self.postings_ready:
            assert self.posting_class_offsets is not None
            assert self.posting_frames is not None
            assert self.posting_scores is not None
            assert self.posting_counts is not None
            cid = int(constraint.class_id)
            if cid < 0 or cid + 1 >= len(self.posting_class_offsets):
                return np.zeros(nframes, dtype=np.float32)
            start = int(self.posting_class_offsets[cid])
            end = int(self.posting_class_offsets[cid + 1])
            out = np.zeros(nframes, dtype=np.float32)
            if end <= start:
                return out
            frames = np.asarray(self.posting_frames[start:end], dtype=np.int64)
            conf = np.asarray(self.posting_scores[start:end], dtype=np.float32)
            if constraint.count is None:
                out[frames] = conf
                return out
            counts = np.asarray(self.posting_counts[start:end], dtype=np.float32)
            diff = np.abs(counts - float(constraint.count))
            quality = np.exp(-0.75 * diff).astype(np.float32)
            out[frames] = conf * quality
            return out

        assert self.offsets is not None
        assert self.class_ids is not None
        assert self.scores is not None
        # Both arrays are memory-mapped. Compare in their native dtype so a
        # query does not allocate a full float32 copy of all ~2.4M detections.
        det_mask = (
            (np.asarray(self.class_ids) == int(constraint.class_id))
            & (np.asarray(self.scores) >= self.min_score)
        )
        positions = np.flatnonzero(det_mask)
        nframes = len(self.metadata)
        if positions.size == 0:
            return np.zeros(nframes, dtype=np.float32)

        frames = np.searchsorted(self.offsets, positions, side="right") - 1
        valid = (frames >= 0) & (frames < nframes)
        frames = frames[valid].astype(np.int64, copy=False)
        det_scores = np.asarray(self.scores[positions[valid]], dtype=np.float32)

        max_conf = np.zeros(nframes, dtype=np.float32)
        np.maximum.at(max_conf, frames, det_scores)
        if constraint.count is None:
            return max_conf

        counts = np.bincount(frames, minlength=nframes).astype(np.float32)
        diff = np.abs(counts - float(constraint.count))
        count_quality = np.exp(-0.75 * diff).astype(np.float32)
        count_quality[counts <= 0] = 0.0
        return max_conf * count_quality

    def _constraint_sparse_postings(
        self,
        constraint: ObjectConstraint,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return only positive posting rows for one constraint.

        Prepared object postings already store one row per (class, frame), so
        materializing a dense 177k-element vector for every query constraint is
        unnecessary.  This helper preserves the exact scoring formula used by
        ``_constraint_vector`` while keeping work proportional to matching
        postings.
        """
        if not self.postings_ready:
            dense = self._constraint_vector(constraint)
            frames = np.flatnonzero(dense > 0).astype(np.int64, copy=False)
            return frames, np.asarray(dense[frames], dtype=np.float32)

        assert self.posting_class_offsets is not None
        assert self.posting_frames is not None
        assert self.posting_scores is not None
        assert self.posting_counts is not None
        cid = int(constraint.class_id)
        if cid < 0 or cid + 1 >= len(self.posting_class_offsets):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        start = int(self.posting_class_offsets[cid])
        end = int(self.posting_class_offsets[cid + 1])
        if end <= start:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        frames = np.asarray(self.posting_frames[start:end], dtype=np.int64)
        scores = np.asarray(self.posting_scores[start:end], dtype=np.float32)
        if constraint.count is None:
            return frames, scores

        counts = np.asarray(self.posting_counts[start:end], dtype=np.float32)
        quality = np.exp(-0.75 * np.abs(counts - float(constraint.count))).astype(np.float32)
        return frames, scores * quality

    def _search_sparse_postings(
        self,
        constraints: list[ObjectConstraint],
        *,
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Exact-equivalent object fusion over the sparse union of hits.

        The previous implementation stacked ``n_constraints x n_frames`` dense
        arrays.  For prepared postings this computes the same

          mean(score) * (0.60 + 0.40 * coverage)

        only on frames that have at least one positive object hit.
        """
        frame_parts: list[np.ndarray] = []
        score_parts: list[np.ndarray] = []
        for constraint in constraints:
            frames, scores = self._constraint_sparse_postings(constraint)
            if frames.size:
                positive = scores > 0
                if np.any(positive):
                    frame_parts.append(frames[positive])
                    score_parts.append(scores[positive])
        if not frame_parts:
            return []

        all_frames = np.concatenate(frame_parts).astype(np.int64, copy=False)
        all_scores = np.concatenate(score_parts).astype(np.float32, copy=False)
        unique_frames, inverse = np.unique(all_frames, return_inverse=True)
        score_sum = np.zeros(unique_frames.size, dtype=np.float32)
        hit_count = np.zeros(unique_frames.size, dtype=np.int16)
        np.add.at(score_sum, inverse, all_scores)
        np.add.at(hit_count, inverse, 1)

        denom = float(len(constraints))
        mean_score = score_sum / denom
        coverage = hit_count.astype(np.float32) / denom
        combined = mean_score * (0.60 + 0.40 * coverage)

        k = min(max(1, int(top_k)), unique_frames.size)
        if unique_frames.size > k:
            local = np.argpartition(combined, -k)[-k:]
        else:
            local = np.arange(unique_frames.size, dtype=np.int64)
        # Deterministic score-desc / index-asc ordering.  The dense path only
        # specified score order; this stable secondary key removes platform
        # dependent tie ordering without changing any non-tied result.
        order = np.lexsort((unique_frames[local], -combined[local]))
        selected = local[order]
        return [(int(unique_frames[i]), float(combined[i])) for i in selected]

    def search(
        self,
        query: str,
        *,
        top_k: int,
        constraints: list[ObjectConstraint] | None = None,
    ) -> tuple[list[dict[str, Any]], list[ObjectConstraint]]:
        if not self.ready:
            return [], []
        constraints = constraints if constraints is not None else self.extract_constraints(query)
        if not constraints:
            return [], []

        if self.postings_ready:
            ranked_pairs = self._search_sparse_postings(constraints, top_k=top_k)
            results: list[dict[str, Any]] = []
            for index, score in ranked_pairs:
                row = dict(self.metadata[index])
                row["index"] = index
                row["cosine_score"] = score
                row["object_score"] = score
                results.append(row)
            return results, constraints

        # Compatibility fallback for legacy indexes that do not have prepared
        # postings yet.
        vectors = [self._constraint_vector(item) for item in constraints]
        stack = np.stack(vectors, axis=0)
        coverage = (stack > 0).mean(axis=0)
        mean_score = stack.mean(axis=0)
        combined = mean_score * (0.60 + 0.40 * coverage)

        k = min(max(1, int(top_k)), len(combined))
        positive = np.flatnonzero(combined > 0)
        if positive.size == 0:
            return [], constraints
        if positive.size > k:
            local = np.argpartition(combined[positive], -k)[-k:]
            indices = positive[local]
        else:
            indices = positive
        indices = indices[np.argsort(combined[indices])[::-1]]

        results: list[dict[str, Any]] = []
        for index in indices:
            row = dict(self.metadata[int(index)])
            row["index"] = int(index)
            row["cosine_score"] = float(combined[int(index)])
            row["object_score"] = float(combined[int(index)])
            results.append(row)
        return results, constraints
