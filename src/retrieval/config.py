from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class RetrievalConfig:
    """Runtime configuration for the shared retrieval package."""

    project_root: Path | None = None

    siglip_model_id: str = "hf-hub:timm/ViT-gopt-16-SigLIP2-384"
    # CPU is the safest live default. A capable GPU can opt in with
    # SIGLIP_DEVICE=cuda without changing source code.
    siglip_device: str = field(
        default_factory=lambda: os.getenv("SIGLIP_DEVICE", "auto").strip() or "auto"
    )

    branch_top_k: int = 500
    final_top_k: int = 100
    chunk_size: int = 8192
    # Exact dense-search backend. auto materializes the fp16 mmap once into
    # contiguous fp32 RAM when safe, removing the old full-corpus cast on every query.
    siglip_search_backend: str = field(
        default_factory=lambda: os.getenv("SIGLIP_SEARCH_BACKEND", "auto").strip().lower() or "auto"
    )

    google_branch_weight: float = 1.00
    qwen_visual_weight: float = 0.45
    qwen_focus_weight: float = 0.35
    fusion_agreement_bonus: float = 0.15
    rrf_k: int = 60

    qwen_query_model: str = field(
        default_factory=lambda: os.getenv("QWEN_QUERY_MODEL", "Qwen/Qwen3-0.6B")
    )
    enable_qwen_expansion: bool = field(
        default_factory=lambda: os.getenv("ENABLE_QWEN_EXPANSION", "1") != "0"
    )

    google_translate_api_key: str = field(
        default_factory=lambda: os.getenv("GOOGLE_TRANSLATE_API_KEY", "").strip()
    )
    google_translate_endpoint: str = (
        "https://translation.googleapis.com/language/translate/v2"
    )
    google_timeout_seconds: int = 8

    allow_deep_translator_fallback: bool = True
    allow_nllb_fallback: bool = True
    nllb_model_id: str = "facebook/nllb-200-distilled-600M"

    max_frames_per_video: int | None = 3

    object_candidate_pool: int = 1500
    object_query_min_score: float = 0.20
    object_cross_class_nms_iou: float = 0.75
    object_class_top_k: int = 5
    object_class_min_sim: float = 0.20
    object_rerank_strength: float = 0.30
    object_factor_min: float = 0.70
    object_factor_max: float = 1.35

    sheet_columns: int = 5
    thumb_width: int = 250
    thumb_height: int = 150
    label_height: int = 62
    branch_preview_k: int = 10

    def __post_init__(self) -> None:
        if self.project_root is None:
            env_root = os.getenv("AIC2026_ROOT", "").strip()
            if env_root:
                self.project_root = Path(env_root).expanduser().resolve()
            else:
                # config.py lives at <project>/src/retrieval/config.py
                self.project_root = Path(__file__).resolve().parents[2]
        else:
            self.project_root = Path(self.project_root).expanduser().resolve()

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def siglip_index_dir(self) -> Path:
        return self.data_dir / "index_siglip2"

    @property
    def siglip_features_path(self) -> Path:
        return self.siglip_index_dir / "features.npy"

    @property
    def siglip_metadata_path(self) -> Path:
        return self.siglip_index_dir / "metadata.jsonl"

    @property
    def object_index_dir(self) -> Path:
        return self.data_dir / "index_objects"

    @property
    def object_offsets_path(self) -> Path:
        return self.object_index_dir / "offsets.npy"

    @property
    def object_class_ids_path(self) -> Path:
        return self.object_index_dir / "class_ids.npy"

    @property
    def object_scores_path(self) -> Path:
        return self.object_index_dir / "scores.npy"

    @property
    def object_boxes_path(self) -> Path:
        return self.object_index_dir / "boxes.npy"

    @property
    def object_classes_path(self) -> Path:
        return self.object_index_dir / "classes.json"

    @property
    def output_dir(self) -> Path:
        path = self.project_root / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path
