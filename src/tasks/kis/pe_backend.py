from __future__ import annotations

import gc
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.retrieval.dense_search import DenseSearchMatrix


class PECoreBackend:
    """Prepared PE-Core index + lazy persistent text encoder.

    `scripts/import_pecore_index.py` is the supported path for the user's
    precomputed `data/pecore/pecore_features.npy` bank. It verifies the raw
    `(video_id,keyframe_id)` metadata against canonical SigLIP metadata and
    writes a row-aligned runtime index without regenerating image embeddings.
    """

    def __init__(
        self,
        project_root: Path,
        metadata: list[dict[str, Any]],
        *,
        index_dir: str,
        model_name: str,
        device: str = "auto",
        chunk_size: int = 8192,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        raw = Path(index_dir)
        self.index_dir = raw if raw.is_absolute() else self.project_root / raw
        self.model_name = str(model_name)
        self.device = self._resolve_device(device)
        self.chunk_size = int(chunk_size)
        self.metadata = metadata
        self.ready = False
        self.error: str | None = None
        self.features: np.ndarray | None = None
        self.search_matrix: DenseSearchMatrix | None = None
        self.model = None
        self.tokenizer = None
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._text_cache_max = 512
        self.model_info: dict[str, Any] = {}

        feature_path = self.index_dir / "features.npy"
        info_path = self.index_dir / "model_info.json"
        if not feature_path.exists() or not info_path.exists():
            self.error = (
                f"Prepared PE index missing under {self.index_dir}. Run: "
                "python scripts/import_pecore_index.py"
            )
            return
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            self.model_info = info if isinstance(info, dict) else {}
            if str(self.model_info.get("model_name")) != self.model_name:
                self.error = (
                    f"PE index model={self.model_info.get('model_name')} "
                    f"but config model={self.model_name}"
                )
                return
            if self.model_info.get("complete") is False:
                self.error = "PE index is marked partial/incomplete"
                return
            if self.model_info.get("alignment_verified") is False:
                self.error = "PE index metadata alignment is not verified"
                return
            features = np.load(feature_path, mmap_mode="r")
            if features.ndim != 2 or features.shape[0] != len(metadata):
                self.error = f"PE index shape mismatch: {features.shape} vs {len(metadata)} rows"
                return
            expected_dim = int(self.model_info.get("embedding_dim", features.shape[1]))
            if int(features.shape[1]) != expected_dim:
                self.error = f"PE index dim mismatch: {features.shape[1]} vs info {expected_dim}"
                return
            self.features = features
            backend = os.getenv("PE_SEARCH_BACKEND", "auto").strip().lower() or "auto"
            self.search_matrix = DenseSearchMatrix(
                features,
                backend=backend,
                chunk_size=self.chunk_size,
                name="pe-core",
            )
            self.ready = True
        except Exception as exc:
            self.error = str(exc)

    @staticmethod
    def _resolve_device(device: str) -> str:
        value = str(device or "auto").strip().lower()
        if value == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if value.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return value

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        try:
            import core.vision_encoder.pe as pe
            import core.vision_encoder.transforms as transforms
        except Exception as exc:
            raise RuntimeError(
                "PE-Core query encoder is not installed. Install the official "
                "facebookresearch/perception_models package; the image index itself "
                "does NOT need to be regenerated."
            ) from exc

        model = pe.CLIP.from_config(self.model_name, pretrained=True)
        context_length = getattr(model, "context_length", None)
        if context_length is None:
            raise RuntimeError("PE-Core model has no context_length")
        tokenizer = transforms.get_text_tokenizer(context_length)

        # PE follows a CLIP/open_clip-style structure. When the implementation
        # exposes `.visual`, the precomputed image bank means that tower is not
        # needed for text queries. Remove it before a CUDA transfer.
        if hasattr(model, "visual"):
            try:
                model.visual = None
            except Exception:
                pass

        try:
            if self.device.startswith("cuda"):
                model = model.half().to(self.device)
            else:
                model = model.float().to(self.device)
        except RuntimeError as exc:
            if self.device.startswith("cuda"):
                print(f"[PE-Core] CUDA text encoder failed ({exc}); using CPU")
                self.device = "cpu"
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                model = model.float().to("cpu")
            else:
                raise

        self.model = model.eval()
        self.tokenizer = tokenizer
        gc.collect()

    @staticmethod
    def _cache_key(query: str) -> str:
        return " ".join(str(query or "").strip().split())

    def encode_text(self, query: str) -> np.ndarray:
        key = self._cache_key(query)
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            return cached.copy()

        self._ensure_model()
        assert self.model is not None and self.tokenizer is not None
        tokens = self.tokenizer([query])
        if isinstance(tokens, dict):
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
        else:
            tokens = tokens.to(self.device)
        with torch.inference_mode():
            if isinstance(tokens, dict):
                try:
                    features = self.model.encode_text(**tokens, normalize=True)
                except TypeError:
                    features = self.model.encode_text(tokens)
            else:
                try:
                    features = self.model.encode_text(tokens, normalize=True)
                except TypeError:
                    features = self.model.encode_text(tokens)
        if isinstance(features, (tuple, list)):
            features = features[0]
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        vector = features.cpu().numpy().astype(np.float32, copy=False)[0]
        if self.features is not None and vector.shape[0] != self.features.shape[1]:
            raise RuntimeError(
                f"PE query dim {vector.shape[0]} != index dim {self.features.shape[1]}"
            )
        self._text_cache[key] = vector.copy()
        self._text_cache.move_to_end(key)
        while len(self._text_cache) > self._text_cache_max:
            self._text_cache.popitem(last=False)
        return vector

    def search(self, query: str, *, top_k: int) -> list[dict[str, Any]]:
        if not self.ready or self.features is None or self.search_matrix is None:
            return []
        vector = self.encode_text(query)
        indices, values = self.search_matrix.topk(vector, top_k)
        output: list[dict[str, Any]] = []
        for idx_value, score_value in zip(indices[0], values[0]):
            idx = int(idx_value)
            row = dict(self.metadata[idx])
            row.update(
                index=idx,
                cosine_score=float(score_value),
                pe_score=float(score_value),
            )
            output.append(row)
        return output

    def search_by_index(self, row_index: int, *, top_k: int, exclude_self: bool = True) -> list[dict[str, Any]]:
        if not self.ready or self.search_matrix is None:
            return []
        vector = self.search_matrix.vector(int(row_index))
        indices, values = self.search_matrix.topk(vector, max(1, int(top_k)) + (1 if exclude_self else 0))
        output: list[dict[str, Any]] = []
        for idx_value, score_value in zip(indices[0], values[0]):
            idx = int(idx_value)
            if exclude_self and idx == int(row_index):
                continue
            row = dict(self.metadata[idx])
            row.update(index=idx, cosine_score=float(score_value), pe_score=float(score_value))
            output.append(row)
            if len(output) >= int(top_k):
                break
        return output

    def warm_text_encoder(self) -> bool:
        """Best-effort eager PE text-tower load for zero-surprise first query."""
        if not self.ready:
            return False
        self._ensure_model()
        return self.model is not None and self.tokenizer is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "error": self.error,
            "model_name": self.model_name,
            "device": self.device,
            "text_model_loaded": self.model is not None,
            "text_cache_entries": len(self._text_cache),
            "search": None if self.search_matrix is None else self.search_matrix.status.to_dict(),
            "alignment": self.model_info.get("alignment_report"),
        }
