from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.retrieval import RetrievalEngine

from .config import TrakeConfig
from .dante import dante_align
from .decomposer import TrakeDecomposer
from .event_retrieval import EventRetriever
from .score_matrix import VideoFrameIndex, slice_video_score_matrix
from .video_aggregation import aggregate_candidate_videos


TRAKE_VERSION = "trake-core-modular-v2-gpt56-2026-08-10"


class TrakePipeline:
    """TRAKE v2: GPT-5.6 decomposition -> event retrieval -> video shortlist -> DANTE."""

    def __init__(
        self,
        retrieval_engine: RetrievalEngine | None = None,
        config: TrakeConfig | None = None,
    ):
        self.retrieval = retrieval_engine or RetrievalEngine()
        self.config = config or TrakeConfig.from_env()
        self.decomposer = TrakeDecomposer(self.retrieval)
        self.event_retriever = EventRetriever(self.retrieval, self.config)
        self.video_frames = VideoFrameIndex(self.retrieval.siglip.metadata)

    def run(self, query: str) -> dict[str, Any]:
        timing: dict[str, float] = {}
        total_start = time.perf_counter()

        start = time.perf_counter()
        decomposition = self.decomposer.decompose(query)
        timing["decomposition"] = time.perf_counter() - start

        start = time.perf_counter()
        event_scores = self.event_retriever.compute_score_matrix(decomposition.events)
        timing["event_score_matrix"] = time.perf_counter() - start

        start = time.perf_counter()
        event_rankings = self.event_retriever.build_rankings(
            decomposition.events,
            event_scores,
        )
        candidates = aggregate_candidate_videos(
            event_rankings,
            self.config.candidate_video_k,
        )
        timing["event_shortlist_and_video_aggregation"] = time.perf_counter() - start

        # TRAKE_GLOBAL_SIGLIP_RESCUE_V1
        __global_rescue_meta = {
            "enabled": False,
            "added_candidates": 0,
            "elapsed_seconds": 0.0,
        }
        start = time.perf_counter()
        if getattr(self.config, "use_global_siglip_rescue", False):
            from .global_rescue import merge_global_siglip_rescue

            __decomp_dict = decomposition.to_dict()
            __rescue_query = str(
                __decomp_dict.get("query_english")
                or query
            )
            candidates, __global_rescue_meta = merge_global_siglip_rescue(
                retrieval=self.retrieval,
                query=__rescue_query,
                candidates=candidates,
                n_events=len(decomposition.events),
                rescue_k=getattr(
                    self.config,
                    "global_siglip_rescue_k",
                    30,
                ),
                rescue_coverage_ratio=getattr(
                    self.config,
                    "global_siglip_rescue_coverage_ratio",
                    1.0,
                ),
            )
        timing["global_siglip_rescue"] = time.perf_counter() - start

        start = time.perf_counter()
        aligned_results: list[dict[str, Any]] = []
        for candidate_rank, candidate in enumerate(candidates, start=1):
            video_id = candidate["video_id"]
            video_data = self.video_frames.get(video_id)
            if video_data is None:
                continue
            frame_indices, positions = video_data
            local_matrix = slice_video_score_matrix(event_scores, frame_indices)
            alignment = dante_align(
                local_matrix,
                positions=positions,
                penalty_lambda=self.config.dante_lambda,
            )
            if alignment is None:
                continue

            sequence: list[dict[str, Any]] = []
            for event_index, local_position in enumerate(alignment["frame_positions"]):
                global_index = int(frame_indices[local_position])
                row = self.retrieval.siglip.metadata[global_index]
                sequence.append(
                    {
                        "event_id": decomposition.events[event_index].event_id,
                        "index": global_index,
                        "keyframe_id": str(row["keyframe_id"]),
                        "keyframe_path": row.get("keyframe_path"),
                        "semantic_score": float(event_scores[event_index, global_index]),
                        "local_position": int(local_position),
                    }
                )

            aligned_results.append(
                {
                    "video_id": video_id,
                    "candidate_rank": candidate_rank,
                    "candidate_coverage": candidate["coverage"],
                    "candidate_coverage_ratio": candidate["coverage_ratio"],
                    "candidate_aggregate_score": candidate["aggregate_score"],
                    "dante_score": alignment["score"],
                    "dante_score_mean": alignment["score_mean"],
                    "sequence": sequence,
                }
            )

        # High-recall event coverage is the first tie-breaker; temporal alignment
        # quality decides among videos with comparable coverage.
        aligned_results.sort(
            key=lambda item: (
                item["candidate_coverage_ratio"],
                item["dante_score_mean"],
                item["candidate_aggregate_score"],
            ),
            reverse=True,
        )
        aligned_results = aligned_results[: self.config.final_video_k]
        timing["dante"] = time.perf_counter() - start
        timing["total"] = time.perf_counter() - total_start

        event_debug: list[dict[str, Any]] = []
        for event, ranking in zip(decomposition.events, event_rankings):
            event_debug.append(
                {
                    "event_id": event.event_id,
                    "anchor": event.anchor,
                    "top_frames": [
                        {
                            "video_id": str(row["video_id"]),
                            "keyframe_id": str(row["keyframe_id"]),
                            "index": int(row["index"]),
                            "score": float(row.get("final_score", row["fusion_score"])),
                        }
                        for row in ranking[: self.config.debug_frames_per_event]
                    ],
                }
            )

        # TRAKE_VLM_PIPELINE
        __vlm_results = aligned_results
        __vlm_meta = {"elapsed_seconds": 0.0}
        if getattr(self.config, 'use_vlm_reranker', False):
            from .vlm_reranker import rerank_dante_results
            __vlm_results, __vlm_meta = rerank_dante_results(
                query=query,
                decomposition=decomposition.to_dict(),
                results=aligned_results,
                config=self.config,
            )

        # TRAKE_DANTE_TOP3_SAFETY_V1
        if (
            getattr(self.config, "use_vlm_reranker", False)
            and getattr(self.config, "use_dante_topk_safety", True)
            and __vlm_results
            and aligned_results
        ):
            __protect_k = max(
                0,
                int(getattr(self.config, "dante_safety_top_k", 3)),
            )
            __final_k = max(
                __protect_k,
                int(getattr(self.config, "dante_safety_final_k", 5)),
            )
            __final_k = min(__final_k, len(__vlm_results))

            def __vid(item: dict[str, Any]) -> str:
                value = str(item.get("video_id") or "").strip()
                if value.lower().endswith(".mp4"):
                    value = value[:-4]
                return value

            __protected_order = [
                __vid(item)
                for item in aligned_results[:__protect_k]
                if __vid(item)
            ]
            __protected = set(__protected_order)

            __top = list(__vlm_results[:__final_k])
            __top_ids = {__vid(item) for item in __top}

            for __protected_id in __protected_order:
                if __protected_id in __top_ids:
                    continue

                __candidate = next(
                    (
                        item
                        for item in __vlm_results
                        if __vid(item) == __protected_id
                    ),
                    None,
                )
                if __candidate is None:
                    continue

                __replace_index = None
                for __j in range(len(__top) - 1, -1, -1):
                    if __vid(__top[__j]) not in __protected:
                        __replace_index = __j
                        break

                if __replace_index is None:
                    break

                __top_ids.discard(__vid(__top[__replace_index]))
                __top[__replace_index] = __candidate
                __top_ids.add(__protected_id)

            __selected_ids = {__vid(item) for item in __top}
            __remainder = [
                item
                for item in __vlm_results
                if __vid(item) not in __selected_ids
            ]
            __vlm_results = __top + __remainder

        # TRAKE_FINAL_VIDEO_DEDUPE_V1
        if __vlm_results:
            __deduped_results: list[dict[str, Any]] = []
            __seen_video_ids: set[str] = set()

            for __item in __vlm_results:
                __video_id = str(__item.get("video_id") or "").strip()
                if __video_id.lower().endswith(".mp4"):
                    __video_id = __video_id[:-4]

                if not __video_id or __video_id in __seen_video_ids:
                    continue

                __seen_video_ids.add(__video_id)
                __deduped_results.append(__item)

            __vlm_results = __deduped_results

        # TRAKE_FINAL_OUTPUT_TIMING_V4
        timing["core_total"] = timing["total"]
        timing["vlm_rerank"] = float(
            __vlm_meta.get("elapsed_seconds", 0.0) or 0.0
        )
        timing["total_end_to_end"] = time.perf_counter() - total_start

        return {
            "version": TRAKE_VERSION,
            "query": query,
            "config": {
                "event_top_k": self.config.event_top_k,
                "candidate_video_k": self.config.candidate_video_k,
                "final_video_k": self.config.final_video_k,
                "event_visual_boost": self.config.event_visual_boost,
                "event_focus_boost": self.config.event_focus_boost,
                "dante_lambda": self.config.dante_lambda,
                "use_object_shortlist": self.config.use_object_shortlist,
                "use_global_siglip_rescue": getattr(self.config, "use_global_siglip_rescue", False),
                "global_siglip_rescue_k": getattr(self.config, "global_siglip_rescue_k", 30),
                "siglip_model": self.retrieval.config.siglip_model_id,
            },
            "decomposition": decomposition.to_dict(),
            "event_top_frames": event_debug,
            "candidate_videos": candidates,
            "global_siglip_rescue": __global_rescue_meta,
            "results": __vlm_results,
            "timing_seconds": timing,
        }

    def save(self, payload: dict[str, Any], filename: str = "trake_results.json") -> Path:
        output_path = self.retrieval.config.output_dir / filename
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    @staticmethod
    def print_summary(payload: dict[str, Any]) -> None:
        decomposition = payload["decomposition"]
        events = decomposition["events"]

        print("\n=== TRAKE DECOMPOSITION ===")
        print("English query:", decomposition["query_english"])
        if decomposition.get("translation_provider"):
            print("Translation provider:", decomposition["translation_provider"])
        if decomposition.get("context"):
            print("Context:", decomposition["context"])
        print("Decomposer:", decomposition.get("decomposer_model", "-"))
        usage = decomposition.get("decomposer_usage") or {}
        if usage:
            print(
                "API tokens:",
                f"input={usage.get('input_tokens', 0)}",
                f"output={usage.get('output_tokens', 0)}",
                f"reasoning={usage.get('reasoning_tokens', 0)}",
                f"total={usage.get('total_tokens', 0)}",
            )
        if decomposition.get("decomposer_attempts", 1) > 1:
            print("Decomposition attempts:", decomposition["decomposer_attempts"])

        for event in events:
            print(f"\n{event['event_id']}: {event['anchor']}")
            print("  visual     :", event["visual"])
            print("  focus      :", event["focus"])
            print("  modalities :", ", ".join(event["modalities"]))
            if event["objects"]:
                print("  objects    :", json.dumps(event["objects"], ensure_ascii=False))

        print("\n=== TRAKE FINAL TOP VIDEOS ===")
        for rank, result in enumerate(payload["results"], start=1):
            if result.get('vlm_score') is not None:
                __before = result.get('dante_rank_before_vlm')
                __before_text = f'#{__before}' if __before is not None else '?'
                print(
                    f'    [VLM] score={float(result.get("vlm_score", 0.0)):.1f} '
                    f'| DANTE_RANK={__before_text} '
                    f'| phase={result.get("vlm_phase", "?")}'
                )
                if result.get('vlm_reason'):
                    print(f'    [VLM] {result["vlm_reason"]}')
            print(
                f"{rank:02d}. {result['video_id']} | "
                f"DANTE={result['dante_score_mean']:.4f} | "
                f"coverage={result['candidate_coverage']}/{len(events)} | "
                f"candidate=#{result['candidate_rank']}"
            )
            for event, frame in zip(events, result["sequence"]):
                print(
                    f"    {event['event_id']} -> KF {frame['keyframe_id']} "
                    f"(score={frame['semantic_score']:.4f}, "
                    f"pos={frame['local_position']})"
                )

        print("\nTiming:")
        for name, seconds in payload["timing_seconds"].items():
            print(f"  {name:38s}: {seconds:.3f}s")
