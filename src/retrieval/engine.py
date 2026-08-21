from __future__ import annotations

import threading
import time
from typing import Any

from .config import RetrievalConfig
from .fusion import anchor_safe_fusion, select_diverse_results, select_raw_results
from .objects import ObjectIndex
from .outputs import create_contact_sheet, save_result_payload
from .query import QueryProcessor
from .siglip import SigLIPBackend


class RetrievalEngine:
    """Shared retrieval API for KIS, Q&A and TRAKE."""

    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or RetrievalConfig()
        self.siglip = SigLIPBackend(self.config)
        self.query = QueryProcessor(self.config)
        # Modern KIS/TRAKE use the specialized shared sparse object branch.
        # The legacy ObjectIndex is still required by RetrievalEngine.search(),
        # but constructing it eagerly at server startup duplicates object-index
        # work/mappings that most live requests never use.  Keep API compatibility
        # through a thread-safe lazy property.
        self._objects: ObjectIndex | None = None
        self._objects_lock = threading.RLock()

    @property
    def objects(self) -> ObjectIndex:
        current = self._objects
        if current is not None:
            return current
        with self._objects_lock:
            if self._objects is None:
                self._objects = ObjectIndex(self.config, self.siglip)
            return self._objects

    def search(
        self,
        query_original: str,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        final_top_k = int(top_k or self.config.final_top_k)
        total_start = time.perf_counter()

        build_start = time.perf_counter()
        branches, build_info, object_constraints = self.query.build_branches(
            query_original
        )
        object_plan = self.objects.build_query_plan(object_constraints)
        build_time = time.perf_counter() - build_start

        search_start = time.perf_counter()
        results_by_branch = self.siglip.search_branches(
            branches,
            self.config.branch_top_k,
        )
        search_time = time.perf_counter() - search_start

        fusion_start = time.perf_counter()
        fused = anchor_safe_fusion(branches, results_by_branch, self.config)
        semantic_results = select_raw_results(fused, final_top_k)
        fusion_time = time.perf_counter() - fusion_start

        object_start = time.perf_counter()
        object_ranked = self.objects.rerank(fused, object_plan)
        raw_results = select_raw_results(object_ranked, final_top_k)
        diverse_results = select_diverse_results(
            object_ranked,
            final_top_k,
            self.config.max_frames_per_video,
        )
        object_time = time.perf_counter() - object_start

        total_time = time.perf_counter() - total_start
        timing = {
            "query_build": build_time,
            "search": search_time,
            "fusion": fusion_time,
            "object_rerank": object_time,
            "total": total_time,
        }

        return {
            "query_original": query_original,
            **build_info,
            "branches": branches,
            "object_constraints": object_constraints,
            "object_query_plan": object_plan,
            "results_by_branch": results_by_branch,
            "semantic_results": semantic_results,
            "results": raw_results,
            "diverse_results": diverse_results,
            "timing_seconds": timing,
            "config": {
                "branch_top_k": self.config.branch_top_k,
                "final_top_k": final_top_k,
                "max_frames_per_video": self.config.max_frames_per_video,
                "fusion": {
                    "type": "anchor_safe",
                    "rrf_k": self.config.rrf_k,
                    "agreement_bonus": self.config.fusion_agreement_bonus,
                },
                "object_rerank": {
                    "enabled": bool(self.objects.ready and object_plan),
                    "candidate_pool": self.config.object_candidate_pool,
                    "query_min_score": self.config.object_query_min_score,
                    "cross_class_nms_iou": self.config.object_cross_class_nms_iou,
                    "rerank_strength": self.config.object_rerank_strength,
                },
            },
        }

    def save_debug_outputs(self, payload: dict[str, Any]) -> dict[str, str]:
        semantic_image = create_contact_sheet(
            payload["semantic_results"],
            "siglip2_semantic_results.jpg",
            self.config,
        )
        object_image = create_contact_sheet(
            payload["results"],
            "siglip2_object_results.jpg",
            self.config,
        )
        diverse_image = create_contact_sheet(
            payload["diverse_results"],
            "siglip2_object_diverse_results.jpg",
            self.config,
        )

        base_payload = {
            key: value
            for key, value in payload.items()
            if key != "results_by_branch"
        }
        semantic_json = save_result_payload(
            {**base_payload, "result_kind": "semantic_raw", "results": payload["semantic_results"]},
            "siglip2_semantic_results.json",
            self.config,
        )
        object_json = save_result_payload(
            {**base_payload, "result_kind": "object_raw", "results": payload["results"]},
            "siglip2_object_results.json",
            self.config,
        )
        diverse_json = save_result_payload(
            {**base_payload, "result_kind": "object_diverse", "results": payload["diverse_results"]},
            "siglip2_object_diverse_results.json",
            self.config,
        )
        return {
            "semantic_image": str(semantic_image),
            "object_image": str(object_image),
            "diverse_image": str(diverse_image),
            "semantic_json": str(semantic_json),
            "object_json": str(object_json),
            "diverse_json": str(diverse_json),
        }

    @staticmethod
    def print_object_plan(payload: dict[str, Any]) -> None:
        print("\n=== OBJECT QUERY PLAN ===")
        plan = payload["object_query_plan"]
        if not plan:
            print("No explicit detector-style object constraints found in this query.")
            return
        for item in plan:
            count = item.get("count")
            count_text = "-" if count is None else str(count)
            print(
                f"- {item['label']} | count={count_text} | "
                f"mode={item.get('count_mode', 'presence')}"
            )
            for match in item["matches"]:
                print(
                    f"    -> {match['entity']} [class_id={match['class_id']}] "
                    f"sim={match['similarity']:.3f} ({match['match_type']})"
                )

    def print_summary(self, payload: dict[str, Any], preview: int = 10) -> None:
        print("\nQueries used for retrieval:")
        for branch in payload["branches"]:
            print(
                f"  {branch['name']} ({branch['kind']}, "
                f"weight={branch['weight']:.2f}): {branch['query']}"
            )
        if payload.get("translation_provider"):
            print("Translation provider:", payload["translation_provider"])

        self.print_object_plan(payload)
        print("\n=== OBJECT-AWARE RESULTS ===")
        for result in payload["results"][:preview]:
            semantic = float(result.get("semantic_score", result["fusion_score"]))
            final_score = float(result.get("final_score", result["fusion_score"]))
            object_score = float(result.get("object_score", 0.0))
            print(
                f"{result['rank']:03d}. {result['video_id']} | "
                f"{result['keyframe_id']} | final={final_score:.6f} | "
                f"sem={semantic:.6f} | obj={object_score:+.3f}"
            )

        timing = payload["timing_seconds"]
        print("\nTiming:")
        print(f"  query build   : {timing['query_build']:.3f}s")
        print(f"  search        : {timing['search']:.3f}s")
        print(f"  fusion        : {timing['fusion']:.3f}s")
        print(f"  object rerank : {timing['object_rerank']:.3f}s")
        print(f"  TOTAL         : {timing['total']:.3f}s")
