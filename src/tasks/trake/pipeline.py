from __future__ import annotations

import json
import sys
import time
import threading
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


TRAKE_VERSION = "trake-final-v2-aic2026-grounded-2026-08-18"


class TrakePipeline:
    """TRAKE v3: decomposition -> auto multimodal event retrieval -> DANTE -> VLM."""

    def __init__(
        self,
        retrieval_engine: RetrievalEngine | None = None,
        config: TrakeConfig | None = None,
    ):
        self.retrieval = retrieval_engine or RetrievalEngine()
        self.config = config or TrakeConfig.from_env()
        self.decomposer = TrakeDecomposer(self.retrieval)
        self.event_retriever = EventRetriever(self.retrieval, self.config)
        self._run_lock = threading.Lock()
        self.video_frames = VideoFrameIndex(self.retrieval.siglip.metadata)

    def _semantic_alternatives(
        self,
        *,
        event_index: int,
        selected_positions: list[int],
        local_matrix,
        frame_indices,
    ) -> list[dict[str, Any]]:
        """Return order-safe, temporally-diverse semantic peaks for one event.

        AIC2026 TRAKE GT windows are narrow.  Surfacing a handful of semantic
        peaks lets the operator correct one event without rerunning retrieval,
        and makes it practical to queue multiple legal Top-k submissions.  The
        candidate range is bounded by the selected neighboring events so every
        suggestion preserves strict event order.
        """
        import numpy as np

        n_events, n_frames = local_matrix.shape
        if not (0 <= event_index < n_events) or n_frames <= 0:
            return []

        chosen = int(selected_positions[event_index])
        lo = int(selected_positions[event_index - 1]) + 1 if event_index > 0 else 0
        hi = int(selected_positions[event_index + 1]) - 1 if event_index + 1 < n_events else n_frames - 1
        lo = max(0, min(lo, n_frames - 1))
        hi = max(lo, min(hi, n_frames - 1))

        scores = np.asarray(local_matrix[event_index], dtype=np.float64)
        order = [int(x) for x in np.argsort(scores[lo : hi + 1])[::-1] + lo]
        # Always expose the current DANTE choice, then add strong temporal peaks.
        candidates: list[int] = [chosen] if lo <= chosen <= hi else []
        radius = max(0, int(getattr(self.config, "dante_alt_nms_radius", 2)))
        limit = max(1, int(getattr(self.config, "dante_alt_top_k", 5)))
        for pos in order:
            if pos in candidates:
                continue
            if radius and any(abs(pos - prev) <= radius for prev in candidates):
                continue
            candidates.append(pos)
            if len(candidates) >= limit:
                break

        output: list[dict[str, Any]] = []
        for pos in candidates[:limit]:
            global_index = int(frame_indices[pos])
            row = self.retrieval.siglip.metadata[global_index]
            event_score = float(local_matrix[event_index, pos])
            semantic_score = (
                float(self.event_retriever.last_semantic_scores[event_index, global_index])
                if self.event_retriever.last_semantic_scores is not None
                else event_score
            )
            output.append(
                {
                    "index": global_index,
                    "keyframe_id": str(row["keyframe_id"]),
                    "keyframe_path": row.get("keyframe_path"),
                    "local_position": int(pos),
                    "event_score": event_score,
                    "semantic_score": semantic_score,
                    "multimodal_bonus": event_score - semantic_score,
                    "is_selected": int(pos) == chosen,
                }
            )
        return output

    def run(self, query: str, *, mode: str = "deep") -> dict[str, Any]:
        """Run one TRAKE request with request-local consistency.

        EventRetriever/TrakeMultimodalEvidence retain diagnostic arrays for the
        current request. The UI has two workers, so concurrent TRAKE calls could
        otherwise overwrite those arrays between scoring and output assembly.
        Serializing one TRAKE pipeline instance prevents cross-request evidence
        leakage while KIS remains independently executable.
        """
        with self._run_lock:
            return self._run_once(query, mode=mode)

    def _run_once(self, query: str, *, mode: str = "deep") -> dict[str, Any]:
        mode = str(mode or "deep").strip().lower()
        if mode not in {"fast", "deep"}:
            raise ValueError("TRAKE mode must be fast or deep")
        timing: dict[str, float] = {}
        total_start = time.perf_counter()

        start = time.perf_counter()
        decomposition = self.decomposer.decompose(query)
        timing["decomposition"] = time.perf_counter() - start

        __decomp_dict = decomposition.to_dict()
        __rescue_query = str(__decomp_dict.get("query_english") or query)
        __reuse_global_rescue = bool(getattr(self.config, "use_global_siglip_rescue", False))

        start = time.perf_counter()
        event_scores = self.event_retriever.compute_score_matrix(
            decomposition.events,
            global_query=__rescue_query if __reuse_global_rescue else None,
        )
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

            candidates, __global_rescue_meta = merge_global_siglip_rescue(
                retrieval=self.retrieval,
                query=__rescue_query,
                candidates=candidates,
                precomputed_scores=self.event_retriever.last_global_query_scores,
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
                candidate_top_k=self.config.dante_candidate_top_k,
                nms_radius=self.config.dante_nms_radius,
            )
            if alignment is None:
                continue

            sequence: list[dict[str, Any]] = []
            for event_index, local_position in enumerate(alignment["frame_positions"]):
                global_index = int(frame_indices[local_position])
                row = self.retrieval.siglip.metadata[global_index]
                __event_score = float(event_scores[event_index, global_index])
                __semantic_score = (
                    float(self.event_retriever.last_semantic_scores[event_index, global_index])
                    if self.event_retriever.last_semantic_scores is not None
                    else __event_score
                )
                sequence.append(
                    {
                        "event_id": decomposition.events[event_index].event_id,
                        "index": global_index,
                        "keyframe_id": str(row["keyframe_id"]),
                        "keyframe_path": row.get("keyframe_path"),
                        "semantic_score": __semantic_score,
                        "event_score": __event_score,
                        "multimodal_bonus": __event_score - __semantic_score,
                        "multimodal_evidence": self.event_retriever.multimodal.evidence_for(
                            event_index, global_index
                        ),
                        "local_position": int(local_position),
                        "alternatives": self._semantic_alternatives(
                            event_index=event_index,
                            selected_positions=alignment["frame_positions"],
                            local_matrix=local_matrix,
                            frame_indices=frame_indices,
                        ),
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
                    "alignment_diagnostics": {
                        "selection_objective_mean": alignment.get("selection_objective_mean"),
                        "gap_penalty_lambda": alignment.get("gap_penalty_lambda"),
                        "candidate_top_k": alignment.get("candidate_top_k"),
                        "nms_radius": alignment.get("nms_radius"),
                    },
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
        # Preserve a same-run DANTE tail for submission export.  The normal
        # operator UI and VLM path keep their configured final_video_k, but
        # export can append additional candidates from THIS EXACT run instead
        # of rerunning a nondeterministic decomposition/VLM pipeline.
        __aligned_export_tail = list(aligned_results[:100])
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
                            "semantic_score": float(row.get("semantic_score", row.get("fusion_score", 0.0))),
                            "multimodal_bonus": float(row.get("multimodal_bonus", 0.0)),
                            "multimodal_evidence": row.get("multimodal_evidence", {}),
                        }
                        for row in ranking[: self.config.debug_frames_per_event]
                    ],
                }
            )

        # TRAKE_VLM_PIPELINE
        __vlm_results = aligned_results
        __vlm_meta = {"elapsed_seconds": 0.0}
        if mode == "deep" and getattr(self.config, 'use_vlm_reranker', False):
            from .vlm_reranker import rerank_dante_results
            __vlm_results, __vlm_meta = rerank_dante_results(
                query=query,
                decomposition=decomposition.to_dict(),
                results=aligned_results,
                config=self.config,
                metadata=self.retrieval.siglip.metadata,
            )

        # TRAKE_DANTE_TOP3_SAFETY_V1
        if (
            mode == "deep"
            and getattr(self.config, "use_vlm_reranker", False)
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

        # Build a rank-preserving export list from this exact search run.
        # 1) Keep the final operator-visible VLM/DANTE ordering exactly.
        # 2) Append the remaining same-run DANTE candidates as the tail.
        # This guarantees that displayed #1/#2/... never disappear merely
        # because the user pressed Export.
        __export_results: list[dict[str, Any]] = []
        __export_seen: set[str] = set()

        def __export_vid(item: dict[str, Any]) -> str:
            value = str(item.get("video_id") or "").strip()
            if value.lower().endswith(".mp4"):
                value = value[:-4]
            return value

        for __item in list(__vlm_results or []) + list(__aligned_export_tail):
            __id = __export_vid(__item)
            if not __id or __id in __export_seen:
                continue
            __export_seen.add(__id)
            __export_results.append(__item)
            if len(__export_results) >= 100:
                break

        # TRAKE_FINAL_OUTPUT_TIMING_V4
        timing["core_total"] = timing["total"]
        timing["vlm_rerank"] = float(
            __vlm_meta.get("elapsed_seconds", 0.0) or 0.0
        )
        timing["total_end_to_end"] = time.perf_counter() - total_start

        return {
            "version": TRAKE_VERSION,
            "query": query,
            "mode": mode,
            "config": {
                "event_top_k": self.config.event_top_k,
                "candidate_video_k": self.config.candidate_video_k,
                "final_video_k": self.config.final_video_k,
                "event_visual_boost": self.config.event_visual_boost,
                "event_focus_boost": self.config.event_focus_boost,
                "dante_lambda": self.config.dante_lambda,
                "dante_candidate_top_k": self.config.dante_candidate_top_k,
                "dante_nms_radius": self.config.dante_nms_radius,
                "dante_alt_top_k": self.config.dante_alt_top_k,
                "use_object_shortlist": self.config.use_object_shortlist,
                "auto_multimodal": self.event_retriever.multimodal.status(),
                "multimodal_boost_strength": self.config.multimodal_boost_strength,
                "use_global_siglip_rescue": getattr(self.config, "use_global_siglip_rescue", False),
                "global_siglip_rescue_k": getattr(self.config, "global_siglip_rescue_k", 30),
                "siglip_model": self.retrieval.config.siglip_model_id,
                "siglip_runtime": self.retrieval.siglip.status(),
                "mode": mode,
            },
            "decomposition": decomposition.to_dict(),
            "event_top_frames": event_debug,
            "event_multimodal_branches": self.event_retriever.multimodal.last_event_branches,
            "candidate_videos": candidates,
            "global_siglip_rescue": __global_rescue_meta,
            "results": __vlm_results,
            # Hidden/operator export payload from the same execution.  The
            # server normalizes this independently for CSV export; the normal
            # UI still consumes only ``results``.
            "export_results": __export_results,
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
            if event.get("ocr_text"):
                print("  ocr_text   :", event["ocr_text"])
            if event.get("asr_text"):
                print("  asr_text   :", event["asr_text"])
            if event["objects"]:
                print("  objects    :", json.dumps(event["objects"], ensure_ascii=False))

        __mm = payload.get("config", {}).get("auto_multimodal", {})
        if __mm:
            print("\n=== AUTO MULTIMODAL ===")
            print(
                "OCR={ocr} OBJECT={object} ASR={asr} CAPTION={caption} PE={pe_core}".format(
                    **__mm
                )
            )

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
                    f"(event={float(frame.get('event_score', frame['semantic_score'])):.4f}, "
                    f"sem={frame['semantic_score']:.4f}, "
                    f"mm={float(frame.get('multimodal_bonus', 0.0)):+.4f}, "
                    f"pos={frame['local_position']})"
                )

        print("\nTiming:")
        for name, seconds in payload["timing_seconds"].items():
            print(f"  {name:38s}: {seconds:.3f}s")
