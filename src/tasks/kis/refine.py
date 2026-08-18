from __future__ import annotations

from typing import Any

import numpy as np

from .metadata import FrameMappingResolver, normalize_video_id


class NeighborRefiner:
    """Cheap within-video neighboring-keyframe rescue using existing SigLIP2."""

    def __init__(self, siglip, resolver: FrameMappingResolver) -> None:
        self.siglip = siglip
        self.resolver = resolver

    def search(
        self,
        query: str,
        ranked_results: list[dict[str, Any]],
        *,
        top_videos: int,
        radius: int,
    ) -> list[dict[str, Any]]:
        selected_indices: set[int] = set()
        seen_videos: set[str] = set()
        for row in ranked_results:
            vid = normalize_video_id(row.get("video_id"))
            if not vid or vid in seen_videos:
                continue
            seen_videos.add(vid)
            try:
                center = int(row["index"])
            except Exception:
                continue
            selected_indices.update(self.resolver.neighbor_indices(center, radius))
            if len(seen_videos) >= max(1, int(top_videos)):
                break

        if not selected_indices:
            return []
        indices = np.array(sorted(selected_indices), dtype=np.int64)
        query_vec = self.siglip.encode_texts([query])[0]
        features = np.asarray(self.siglip.features[indices], dtype=np.float32)
        scores = features @ query_vec
        order = np.argsort(scores)[::-1]
        output: list[dict[str, Any]] = []
        for pos in order:
            index = int(indices[pos])
            row = dict(self.siglip.metadata[index])
            row["index"] = index
            row["cosine_score"] = float(scores[pos])
            row["neighbor_refine_score"] = float(scores[pos])
            output.append(row)
        return output
