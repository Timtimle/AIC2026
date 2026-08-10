from __future__ import annotations

import gc
import json
from typing import Any

import numpy as np
import open_clip
import torch

from .config import RetrievalConfig


class SigLIPBackend:
    """Load the cached image index and provide batched text-to-frame search."""

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self.features: np.ndarray
        self.metadata: list[dict[str, Any]]
        self.model = None
        self.tokenizer = None
        self._load_index()
        self._load_text_encoder()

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
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.siglip_model_id,
            device=self.config.siglip_device,
            precision="fp16",
        )
        self.tokenizer = open_clip.get_tokenizer(self.config.siglip_model_id)

        if hasattr(model, "visual"):
            model.visual = None
        self.model = model.float().eval()
        gc.collect()
        print("SigLIP2 text encoder ready")

    def encode_texts(self, queries: list[str]) -> np.ndarray:
        if not queries:
            raise ValueError("queries must not be empty")
        assert self.model is not None
        assert self.tokenizer is not None

        tokens = self.tokenizer(queries)
        if isinstance(tokens, dict):
            tokens = {
                key: value.to(self.config.siglip_device)
                for key, value in tokens.items()
            }
        else:
            tokens = tokens.to(self.config.siglip_device)

        with torch.inference_mode():
            if isinstance(tokens, dict):
                try:
                    text_features = self.model.encode_text(**tokens, normalize=True)
                except TypeError:
                    text_features = self.model.encode_text(tokens, normalize=True)
            else:
                text_features = self.model.encode_text(tokens, normalize=True)

        vectors = text_features.float().cpu().numpy().astype(np.float32)
        if vectors.ndim != 2:
            raise RuntimeError(f"Invalid text embedding shape: {vectors.shape}")
        if vectors.shape[1] != self.features.shape[1]:
            raise RuntimeError(
                f"Query dim {vectors.shape[1]} != index dim {self.features.shape[1]}"
            )
        return vectors

    def search_branches(
        self,
        branches: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, list[dict[str, Any]]]:
        if not branches:
            raise ValueError("branches must not be empty")

        top_k = min(int(top_k), self.features.shape[0])
        query_vectors = self.encode_texts([branch["query"] for branch in branches])
        branch_count = len(branches)

        best_scores = np.full((branch_count, top_k), -np.inf, dtype=np.float32)
        best_indices = np.full((branch_count, top_k), -1, dtype=np.int64)

        for start in range(0, self.features.shape[0], self.config.chunk_size):
            end = min(start + self.config.chunk_size, self.features.shape[0])
            block = np.asarray(self.features[start:end], dtype=np.float32)
            scores_matrix = block @ query_vectors.T

            for branch_index in range(branch_count):
                scores = scores_matrix[:, branch_index]
                local_k = min(top_k, scores.shape[0])
                if local_k == scores.shape[0]:
                    local_indices = np.arange(scores.shape[0])
                else:
                    local_indices = np.argpartition(scores, -local_k)[-local_k:]

                candidate_scores = np.concatenate(
                    [best_scores[branch_index], scores[local_indices]]
                )
                candidate_indices = np.concatenate(
                    [best_indices[branch_index], local_indices + start]
                )

                selected_count = min(top_k, candidate_scores.shape[0])
                if selected_count == candidate_scores.shape[0]:
                    selected = np.arange(candidate_scores.shape[0])
                else:
                    selected = np.argpartition(
                        candidate_scores, -selected_count
                    )[-selected_count:]

                best_scores[branch_index] = candidate_scores[selected]
                best_indices[branch_index] = candidate_indices[selected]

        results_by_branch: dict[str, list[dict[str, Any]]] = {}
        for branch_index, branch in enumerate(branches):
            order = np.argsort(best_scores[branch_index])[::-1]
            branch_results: list[dict[str, Any]] = []
            for rank_position in order:
                index = int(best_indices[branch_index, rank_position])
                if index < 0:
                    continue
                record = self.metadata[index].copy()
                record["index"] = index
                record["cosine_score"] = float(
                    best_scores[branch_index, rank_position]
                )
                branch_results.append(record)
            results_by_branch[branch["name"]] = branch_results
        return results_by_branch
