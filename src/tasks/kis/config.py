from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class KISConfig:
    """Competition-oriented Textual KIS configuration.

    Defaults stay conservative: the proven SigLIP2 path is always available;
    auxiliary indexes only participate when they exist and are explicitly
    useful for the query. Expensive experimental branches are opt-in.
    """

    profile: str = "competition"  # fast | competition | best

    branch_top_k: int = 2000
    candidate_pool: int = 2000
    final_top_k: int = 100
    max_frames_per_video: int | None = 3
    preview_k: int = 20

    # Query processing. The small local Qwen rewrite is intentionally OFF in
    # the competition profile because current KIS regression showed almost no
    # rank change versus the literal anchor while it adds latency.
    use_query_expansion: bool = False

    # Vietnamese -> English preprocessing. One API call, then persistent cache.
    use_vietnamese_api_translation: bool = True
    translation_model: str = "gpt-5.6-luna"
    translation_anchor_weight: float = 1.00
    translation_visual_weight: float = 0.85
    # Legacy field name kept for compatibility. True means fail open to the
    # original Vietnamese query via multilingual SigLIP2; no heavy MT model is
    # loaded on the emergency path.
    translation_fallback_to_shared: bool = True
    translation_max_output_tokens: int = 160
    translation_cache_enabled: bool = True
    translation_cache_path: str = "outputs/kis_cache/translation_cache.json"

    # Existing detector index: used as a low-weight retrieval/rescue branch,
    # never as a hard filter or destructive multiplier.
    use_object_branch: bool = False
    object_branch_weight: float = 0.22
    object_top_k: int = 800
    object_min_score: float = 0.20
    object_max_constraints: int = 4

    # Optional precomputed text side-index (OCR / ASR / captions).
    use_text_index: bool = False
    text_index_path: str = "data/index_kis_text/kis_text.sqlite3"
    # Weak OCR evidence remains conservative, but exact/near-exact visible-text
    # matches are authoritative for text-specific KIS queries.
    ocr_branch_weight: float = 0.38
    ocr_strong_branch_weight: float = 1.00
    ocr_exact_branch_weight: float = 1.60
    ocr_exact_top_k: int = 120
    asr_branch_weight: float = 0.28
    caption_branch_weight: float = 0.18
    text_branch_top_k: int = 600
    caption_always_on: bool = False

    # Optional Perception Encoder second backbone. The base dataclass stays off
    # for library safety; the competition profile enables it when a verified
    # prepared index exists, while FAST mode bypasses it at query time.
    use_pe_core: bool = False
    pe_model_name: str = "PE-Core-L14-336"
    pe_device: str = "auto"
    pe_index_dir: str = "data/index_pe_core"
    pe_branch_weight: float = 0.42
    pe_top_k: int = 1200

    # High-confidence temporal-KIS rescue. Some official KIS descriptions span
    # several ordered states even though submission still requires one frame.
    # This branch reuses the existing SigLIP2 bank + DANTE and is gated by a
    # conservative deterministic router; ordinary KIS remains byte-for-byte on
    # the established ranking path when the router does not fire.
    use_temporal_kis: bool = False
    temporal_kis_min_confidence: float = 0.85
    temporal_kis_max_stages: int = 12
    temporal_kis_stage_top_k: int = 1000
    temporal_kis_candidate_video_k: int = 120
    temporal_kis_global_rescue_videos: int = 40
    temporal_kis_branch_weight: float = 1.10
    temporal_kis_frames_per_video: int = 3
    temporal_kis_dante_candidate_top_k: int = 64
    temporal_kis_dante_nms_radius: int = 1

    # Small local temporal/keyframe refinement inside candidate videos. It only
    # scores neighboring *precomputed keyframes*; it never scans whole videos.
    use_neighbor_refine: bool = False
    neighbor_radius: int = 3
    neighbor_top_videos: int = 12
    neighbor_branch_weight: float = 0.24

    # Multimodal rank fusion.
    multimodal_rrf_k: int = 60
    multimodal_agreement_bonus: float = 0.10
    # Research-only zero-shot mixture: query route + branch agreement can
    # modestly boost already-enabled modalities. Competition stays fixed until
    # a real-data ablation accepts the change.
    use_adaptive_fusion: bool = False
    adaptive_fusion_max_multiplier: float = 1.35
    adaptive_fusion_agreement_top_k: int = 100

    # Exact AIC keyframe -> original frame mapping.
    mapping_dir: str = "data/mapping/map-keyframes"
    media_info_dir: str = "data/metadata/media-info"

    default_result_source: str = "fusion"  # anchor | fusion
    # Interactive modes: fast=SigLIP only, auto=routed multimodal + PE,
    # dual=force SigLIP+PE, pe=PE-only rescue.
    default_search_mode: str = "auto"
    preload_frame_mapping: bool = True

    # Live-run latency policy. Optional components should fail open, not crash.
    warning_total_seconds: float = 30.0

    @classmethod
    def for_profile(cls, profile: str, **overrides) -> "KISConfig":
        profile = str(profile or "competition").strip().lower()
        if profile not in {"fast", "competition", "best"}:
            raise ValueError("profile must be: fast, competition, or best")

        values: dict[str, object] = {"profile": profile}
        if profile == "fast":
            values.update(
                use_query_expansion=False,
                use_object_branch=False,
                use_text_index=False,
                use_pe_core=False,
                use_temporal_kis=False,
                use_neighbor_refine=False,
                max_frames_per_video=3,
            )
        elif profile == "competition":
            # Competition profile loads prepared auxiliary indexes once, but
            # query routing decides whether sparse branches actually run. PE is
            # available as the complementary visual backbone; the UI can switch
            # to `fast` instantly if the operator wants SigLIP-only latency.
            values.update(
                use_query_expansion=False,
                use_object_branch=True,
                use_text_index=True,
                caption_always_on=False,
                use_pe_core=True,
                use_temporal_kis=True,
                use_neighbor_refine=False,
                max_frames_per_video=3,
            )
        else:  # best = research profile; must be ablated before live freeze
            values.update(
                use_query_expansion=False,
                use_object_branch=True,
                use_text_index=True,
                caption_always_on=False,
                use_pe_core=True,
                use_temporal_kis=True,
                use_neighbor_refine=True,
                use_adaptive_fusion=True,
                max_frames_per_video=3,
            )

        values.update(overrides)
        return cls(**values)

    def resolve_path(self, project_root: Path, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else project_root / path
