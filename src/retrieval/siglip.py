from __future__ import annotations

import gc
import json
import threading
from collections import OrderedDict
from typing import Any

import numpy as np
import open_clip
import torch

from .config import RetrievalConfig
from .dense_search import DenseSearchMatrix


class SigLIPBackend:
    """Cached SigLIP2 image bank + persistent text encoder.

    Performance-critical properties:
    - the image bank is prepared once by DenseSearchMatrix instead of being
      converted fp16->fp32 on every query;
    - the vision tower is removed before the remaining text encoder is moved to
      CUDA, avoiding a needless full-model VRAM transfer;
    - normalized text embeddings are cached with a bounded LRU.
    """

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self.features: np.ndarray
        self.metadata: list[dict[str, Any]]
        self.model = None
        self.tokenizer = None
        self.device = self._resolve_device(str(self.config.siglip_device))
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._text_cache_max = 512
        # KIS and TRAKE share this backend and can be dispatched by separate
        # UI workers. Serialize only text encoding/cache mutation; exact matrix
        # search remains outside this lock.
        self._encode_lock = threading.RLock()
        self._load_index()
        self.search_matrix = DenseSearchMatrix(
            self.features,
            backend=self.config.siglip_search_backend,
            chunk_size=self.config.chunk_size,
            name="siglip2",
        )
        self._load_text_encoder()

    @staticmethod
    def _resolve_device(value: str) -> str:
        value = str(value or "auto").strip().lower()
        if value == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if value.startswith("cuda") and not torch.cuda.is_available():
            print("[SigLIP2] CUDA requested but unavailable; falling back to CPU")
            return "cpu"
        return value

    def _load_index(self) -> None:
        features_path = self.config.siglip_features_path
        metadata_path = self.config.siglip_metadata_path
        if not features_path.exists():
            raise FileNotFoundError(f"SigLIP2 index not found: {features_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"SigLIP2 metadata not found: {metadata_path}")

        print("Loading SigLIP2 index...")
        self.features = np.load(features_path, mmap_mode="r")
        with metadata_path.open("r", encoding="utf-8") as file:
            self.metadata = [json.loads(line) for line in file if line.strip()]

        if self.features.ndim != 2:
            raise RuntimeError(f"Invalid index shape: {self.features.shape}")
        if self.features.shape[0] != len(self.metadata):
            raise RuntimeError(
                f"Feature vectors: {self.features.shape[0]}, "
                f"metadata rows: {len(self.metadata)}"
            )
        print("Index shape:", self.features.shape)
        print("Metadata rows:", len(self.metadata))

    def _load_text_encoder(self) -> None:
        print("\nLoading SigLIP2 text encoder...")
        # Load on CPU first so the vision tower can be discarded BEFORE any
        # CUDA transfer. The old code loaded the complete vision+text model on
        # CUDA then set model.visual=None, causing avoidable transient VRAM use.
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.siglip_model_id,
            device="cpu",
            precision="fp32",
        )
        self.tokenizer = open_clip.get_tokenizer(self.config.siglip_model_id)
        if hasattr(model, "visual"):
            model.visual = None

        try:
            if self.device.startswith("cuda"):
                model = model.half().to(self.device)
            else:
                model = model.float().to(self.device)
        except RuntimeError as exc:
            if self.device.startswith("cuda"):
                print(f"[SigLIP2] CUDA text encoder failed ({exc}); using CPU")
                self.device = "cpu"
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                model = model.float().to("cpu")
            else:
                raise

        self.model = model.eval()
        gc.collect()
        print(
            "SigLIP2 text encoder ready | device=",
            self.device,
            "| search=",
            self.search_matrix.status.to_dict(),
        )

    @staticmethod
    def _cache_key(text: str) -> str:
        return " ".join(str(text or "").strip().split())

    def _cache_get(self, text: str) -> np.ndarray | None:
        key = self._cache_key(text)
        value = self._text_cache.get(key)
        if value is None:
            return None
        self._text_cache.move_to_end(key)
        return value.copy()

    def _cache_put(self, text: str, vector: np.ndarray) -> None:
        key = self._cache_key(text)
        self._text_cache[key] = np.asarray(vector, dtype=np.float32).copy()
        self._text_cache.move_to_end(key)
        while len(self._text_cache) > self._text_cache_max:
            self._text_cache.popitem(last=False)

    def encode_texts(self, queries: list[str]) -> np.ndarray:
        with self._encode_lock:
            if not queries:
                raise ValueError("queries must not be empty")
            assert self.model is not None
            assert self.tokenizer is not None

            output: list[np.ndarray | None] = [None] * len(queries)
            missing_texts: list[str] = []
            missing_positions: list[int] = []
            for i, query in enumerate(queries):
                cached = self._cache_get(query)
                if cached is not None:
                    output[i] = cached
                else:
                    missing_texts.append(query)
                    missing_positions.append(i)

            if missing_texts:
                tokens = self.tokenizer(missing_texts)
                if isinstance(tokens, dict):
                    tokens = {key: value.to(self.device) for key, value in tokens.items()}
                else:
                    tokens = tokens.to(self.device)

                with torch.inference_mode():
                    if isinstance(tokens, dict):
                        try:
                            text_features = self.model.encode_text(**tokens, normalize=True)
                        except TypeError:
                            text_features = self.model.encode_text(tokens, normalize=True)
                    else:
                        text_features = self.model.encode_text(tokens, normalize=True)

                vectors = text_features.float().cpu().numpy().astype(np.float32, copy=False)
                if vectors.ndim != 2:
                    raise RuntimeError(f"Invalid text embedding shape: {vectors.shape}")
                if vectors.shape[1] != self.features.shape[1]:
                    raise RuntimeError(
                        f"Query dim {vectors.shape[1]} != index dim {self.features.shape[1]}"
                    )
                for pos, query, vec in zip(missing_positions, missing_texts, vectors):
                    output[pos] = vec.copy()
                    self._cache_put(query, vec)

            return np.stack([np.asarray(vec, dtype=np.float32) for vec in output], axis=0)

    def score_texts(self, queries: list[str]) -> np.ndarray:
        """Return exact normalized-IP scores as shape (queries, frames)."""
        return self.search_matrix.score(self.encode_texts(queries))

    def search_branches(
        self,
        branches: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, list[dict[str, Any]]]:
        if not branches:
            raise ValueError("branches must not be empty")

        query_vectors = self.encode_texts([str(branch["query"]) for branch in branches])
        indices, values = self.search_matrix.topk(query_vectors, top_k)

        results_by_branch: dict[str, list[dict[str, Any]]] = {}
        for branch_index, branch in enumerate(branches):
            rows: list[dict[str, Any]] = []
            for idx_value, score_value in zip(indices[branch_index], values[branch_index]):
                idx = int(idx_value)
                record = self.metadata[idx].copy()
                record["index"] = idx
                record["cosine_score"] = float(score_value)
                rows.append(record)
            results_by_branch[str(branch["name"])] = rows
        return results_by_branch

    def search_by_index(self, row_index: int, top_k: int, *, exclude_self: bool = True) -> list[dict[str, Any]]:
        """Image-to-image retrieval using the already indexed keyframe vector."""
        vector = self.search_matrix.vector(int(row_index))
        extra = 1 if exclude_self else 0
        indices, values = self.search_matrix.topk(vector, max(1, int(top_k)) + extra)
        output: list[dict[str, Any]] = []
        for idx_value, score_value in zip(indices[0], values[0]):
            idx = int(idx_value)
            if exclude_self and idx == int(row_index):
                continue
            item = dict(self.metadata[idx])
            item.update(index=idx, cosine_score=float(score_value), image_similarity_score=float(score_value))
            output.append(item)
            if len(output) >= int(top_k):
                break
        return output

    def status(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "text_cache_entries": len(self._text_cache),
            "search": self.search_matrix.status.to_dict(),
        }
