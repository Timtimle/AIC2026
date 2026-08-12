from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class TrakeConfig:
    """Runtime configuration for the TRAKE pipeline."""

    # TRAKE_VLM_CONFIG
    use_vlm_reranker: bool = True
    vlm_model: str = "gpt-4.1"
    vlm_top_k: int = 20
    vlm_refine_top: int = 5
    vlm_refine_frames_per_event: int = 3
    vlm_refine_frame_radius: int = 4
    vlm_refine_dante_top: int = 5
    vlm_refine_pool_max: int = 8
    use_dante_topk_safety: bool = True
    dante_safety_top_k: int = 3
    dante_safety_final_k: int = 5
    use_global_siglip_rescue: bool = True
    global_siglip_rescue_k: int = 30
    global_siglip_rescue_coverage_ratio: float = 1.0

    event_top_k: int = 1500
    candidate_video_k: int = 100
    final_video_k: int = 20

    # Auxiliary rewrites may improve recall, but the event anchor remains primary.
    event_visual_boost: float = 0.15
    event_focus_boost: float = 0.10

    # Linear temporal gap penalty used by DANTE.
    dante_lambda: float = 0.003

    # Use object metadata only for the event shortlist. DANTE stays semantic in v1.
    use_object_shortlist: bool = True

    # Number of frames kept per event in the saved debug output.
    debug_frames_per_event: int = 20

    @classmethod
    def from_env(cls) -> "TrakeConfig":
        return cls(
            event_top_k=int(os.getenv("TRAKE_EVENT_TOP_K", "1500")),
            candidate_video_k=int(os.getenv("TRAKE_CANDIDATE_VIDEO_K", "100")),
            final_video_k=int(os.getenv("TRAKE_FINAL_VIDEO_K", "20")),
            event_visual_boost=float(os.getenv("TRAKE_EVENT_VISUAL_BOOST", "0.15")),
            event_focus_boost=float(os.getenv("TRAKE_EVENT_FOCUS_BOOST", "0.10")),
            dante_lambda=float(os.getenv("TRAKE_DANTE_LAMBDA", "0.003")),
            use_object_shortlist=os.getenv("TRAKE_USE_OBJECT_SHORTLIST", "1") != "0",
            debug_frames_per_event=int(os.getenv("TRAKE_DEBUG_FRAMES", "20")),
        )
