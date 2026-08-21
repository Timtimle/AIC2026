from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class TrakeConfig:
    """Runtime configuration for the TRAKE pipeline."""

    # TRAKE_VLM_CONFIG
    use_vlm_reranker: bool = True
    vlm_model: str = "gpt-5.6-sol"
    vlm_reasoning_coarse: str = "low"
    vlm_reasoning_refine: str = "medium"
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

    # Automatic multimodal event evidence. SigLIP2 stays the base retriever;
    # these branches are sparse, confidence-gated rescue signals.
    use_multimodal_evidence: bool = True
    use_ocr: bool = True
    use_object: bool = True
    use_asr: bool = True
    # Full-corpus captions are intentionally not part of the current AIC data.
    use_caption: bool = False
    use_pe_core: bool = True

    text_index_path: str = "data/index_kis_text/kis_text.sqlite3"
    ocr_top_k: int = 600
    asr_top_k: int = 500
    caption_top_k: int = 500
    object_top_k: int = 800
    pe_top_k: int = 1000

    ocr_weight: float = 1.20
    asr_weight: float = 0.80
    caption_weight: float = 0.25
    object_weight: float = 0.45
    pe_weight: float = 0.40

    object_min_score: float = 0.20
    object_max_constraints: int = 4
    pe_model_name: str = "PE-Core-L14-336"
    pe_index_dir: str = "data/index_pe_core"
    pe_device: str = "auto"

    multimodal_boost_strength: float = 0.65
    multimodal_boost_cap: float = 1.50
    multimodal_agreement_bonus: float = 0.12
    multimodal_min_scale: float = 0.015
    exact_text_rescue_margin: float = 0.20

    event_top_k: int = 1500
    candidate_video_k: int = 100
    final_video_k: int = 20

    # Auxiliary rewrites may improve recall, but the event anchor remains primary.
    event_visual_boost: float = 0.15
    event_focus_boost: float = 0.10

    # AIC2026 scores each semantic event independently once the video is correct.
    # There is no reward for making the selected event frames artificially close
    # together, so the default temporal-gap penalty is intentionally zero.
    dante_lambda: float = 0.0
    # Keep strong but temporally diverse per-event candidates during alignment.
    dante_candidate_top_k: int = 96
    dante_nms_radius: int = 1
    # Semantic alternatives surfaced in the TRAKE inspector for fast manual
    # correction / Top-k submission construction.
    dante_alt_top_k: int = 5
    dante_alt_nms_radius: int = 2

    # Legacy hard object rerank is kept OFF. Multimodal object evidence above
    # is rank-based and feeds both shortlist + DANTE without hard filtering.
    use_object_shortlist: bool = False

    # Number of frames kept per event in the saved debug output.
    debug_frames_per_event: int = 20

    @classmethod
    def from_env(cls) -> "TrakeConfig":
        def flag(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            return raw.strip().lower() not in {"0", "false", "no", "off"}

        def reasoning(name: str, default: str) -> str:
            value = (os.getenv(name, default) or default).strip().lower()
            return value if value in {"none", "minimal", "low", "medium", "high"} else default

        return cls(
            use_vlm_reranker=flag("TRAKE_USE_VLM_RERANKER", True),
            vlm_model=(os.getenv("TRAKE_VLM_MODEL", "gpt-5.6-sol") or "gpt-5.6-sol").strip(),
            vlm_reasoning_coarse=reasoning("TRAKE_VLM_REASONING_COARSE", "low"),
            vlm_reasoning_refine=reasoning("TRAKE_VLM_REASONING_REFINE", "medium"),
            vlm_top_k=int(os.getenv("TRAKE_VLM_TOP_K", "20")),
            vlm_refine_top=int(os.getenv("TRAKE_VLM_REFINE_TOP", "5")),
            vlm_refine_frames_per_event=int(os.getenv("TRAKE_VLM_REFINE_FRAMES_PER_EVENT", "3")),
            vlm_refine_frame_radius=int(os.getenv("TRAKE_VLM_REFINE_FRAME_RADIUS", "4")),
            vlm_refine_dante_top=int(os.getenv("TRAKE_VLM_REFINE_DANTE_TOP", "5")),
            vlm_refine_pool_max=int(os.getenv("TRAKE_VLM_REFINE_POOL_MAX", "8")),
            use_dante_topk_safety=flag("TRAKE_USE_DANTE_SAFETY", True),
            dante_safety_top_k=int(os.getenv("TRAKE_DANTE_SAFETY_TOP_K", "3")),
            dante_safety_final_k=int(os.getenv("TRAKE_DANTE_SAFETY_FINAL_K", "5")),
            use_global_siglip_rescue=flag("TRAKE_USE_GLOBAL_SIGLIP_RESCUE", True),
            global_siglip_rescue_k=int(os.getenv("TRAKE_GLOBAL_SIGLIP_RESCUE_K", "30")),
            global_siglip_rescue_coverage_ratio=float(os.getenv("TRAKE_GLOBAL_SIGLIP_RESCUE_COVERAGE", "1.0")),
            use_multimodal_evidence=flag("TRAKE_USE_MULTIMODAL", True),
            use_ocr=flag("TRAKE_USE_OCR", True),
            use_object=flag("TRAKE_USE_OBJECT", True),
            use_asr=flag("TRAKE_USE_ASR", True),
            use_caption=flag("TRAKE_USE_CAPTION", False),
            use_pe_core=flag("TRAKE_USE_PE", True),
            text_index_path=os.getenv("TRAKE_TEXT_INDEX", "data/index_kis_text/kis_text.sqlite3"),
            ocr_top_k=int(os.getenv("TRAKE_OCR_TOP_K", "600")),
            asr_top_k=int(os.getenv("TRAKE_ASR_TOP_K", "500")),
            caption_top_k=int(os.getenv("TRAKE_CAPTION_TOP_K", "500")),
            object_top_k=int(os.getenv("TRAKE_OBJECT_TOP_K", "800")),
            pe_top_k=int(os.getenv("TRAKE_PE_TOP_K", "1000")),
            ocr_weight=float(os.getenv("TRAKE_OCR_WEIGHT", "1.20")),
            asr_weight=float(os.getenv("TRAKE_ASR_WEIGHT", "0.80")),
            caption_weight=float(os.getenv("TRAKE_CAPTION_WEIGHT", "0.25")),
            object_weight=float(os.getenv("TRAKE_OBJECT_WEIGHT", "0.45")),
            pe_weight=float(os.getenv("TRAKE_PE_WEIGHT", "0.40")),
            object_min_score=float(os.getenv("TRAKE_OBJECT_MIN_SCORE", "0.20")),
            object_max_constraints=int(os.getenv("TRAKE_OBJECT_MAX_CONSTRAINTS", "4")),
            pe_model_name=os.getenv("TRAKE_PE_MODEL", "PE-Core-L14-336"),
            pe_index_dir=os.getenv("TRAKE_PE_INDEX", "data/index_pe_core"),
            pe_device=os.getenv("TRAKE_PE_DEVICE", "auto"),
            multimodal_boost_strength=float(os.getenv("TRAKE_MM_BOOST", "0.65")),
            multimodal_boost_cap=float(os.getenv("TRAKE_MM_CAP", "1.50")),
            multimodal_agreement_bonus=float(os.getenv("TRAKE_MM_AGREEMENT", "0.12")),
            multimodal_min_scale=float(os.getenv("TRAKE_MM_MIN_SCALE", "0.015")),
            exact_text_rescue_margin=float(os.getenv("TRAKE_EXACT_TEXT_RESCUE", "0.20")),
            event_top_k=int(os.getenv("TRAKE_EVENT_TOP_K", "1500")),
            candidate_video_k=int(os.getenv("TRAKE_CANDIDATE_VIDEO_K", "100")),
            final_video_k=int(os.getenv("TRAKE_FINAL_VIDEO_K", "20")),
            event_visual_boost=float(os.getenv("TRAKE_EVENT_VISUAL_BOOST", "0.15")),
            event_focus_boost=float(os.getenv("TRAKE_EVENT_FOCUS_BOOST", "0.10")),
            dante_lambda=float(os.getenv("TRAKE_DANTE_LAMBDA", "0.0")),
            dante_candidate_top_k=int(os.getenv("TRAKE_DANTE_CANDIDATE_TOP_K", "96")),
            dante_nms_radius=int(os.getenv("TRAKE_DANTE_NMS_RADIUS", "1")),
            dante_alt_top_k=int(os.getenv("TRAKE_DANTE_ALT_TOP_K", "5")),
            dante_alt_nms_radius=int(os.getenv("TRAKE_DANTE_ALT_NMS_RADIUS", "2")),
            use_object_shortlist=flag("TRAKE_USE_OBJECT_SHORTLIST", False),
            debug_frames_per_event=int(os.getenv("TRAKE_DEBUG_FRAMES", "20")),
        )
