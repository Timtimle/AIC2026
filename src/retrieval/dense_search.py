from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def _available_memory_bytes() -> int | None:
    """Best-effort free/available system-memory probe without hard dependency."""
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
        except Exception:
            pass
    try:
        pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        return pages * page_size
    except Exception:
        return None


@dataclass(slots=True)
class DenseSearchStatus:
    backend: str
    rows: int
    dim: int
    source_dtype: str
    resident_dtype: str
    resident_mebibytes: float
    warm_seconds: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "rows": self.rows,
            "dim": self.dim,
            "source_dtype": self.source_dtype,
            "resident_dtype": self.resident_dtype,
            "resident_mib": round(self.resident_mebibytes, 1),
            "warm_seconds": round(self.warm_seconds, 4),
            "detail": self.detail,
        }


class DenseSearchMatrix:
    """Reusable exact inner-product search over a normalized feature matrix.

    The old runtime converted every mmap chunk from fp16 to fp32 for every
    query. With ~177k frames this copy/cast often costs more than the dot
    product itself. This class performs the conversion once (RAM backend), or
    can keep an fp16 CUDA tensor when explicitly requested. `mmap` preserves
    the legacy low-memory behavior as a safe fallback.

    Backends:
      auto  -> prefer one-time float32 RAM materialization when memory permits
      ram   -> force one-time contiguous float32 RAM matrix
      cuda  -> keep fp16 feature matrix on CUDA and use torch.topk/matmul
      mmap  -> low-memory chunked exact search (legacy-compatible)

    Ranking remains exact exhaustive IP/cosine; there is no ANN recall loss.
    """

    def __init__(
        self,
        features: np.ndarray,
        *,
        backend: str = "auto",
        chunk_size: int = 8192,
        name: str = "dense",
    ) -> None:
        if features.ndim != 2:
            raise ValueError(f"{name}: feature matrix must be 2-D, got {features.shape}")
        self.features = features
        self.rows, self.dim = map(int, features.shape)
        self.chunk_size = max(256, int(chunk_size))
        self.name = str(name)
        self.requested_backend = str(backend or "auto").strip().lower()
        self.backend = "mmap"
        self._ram: np.ndarray | None = None
        self._cuda = None
        self._torch = None
        self._lock = threading.Lock()
        self._warm_seconds = 0.0
        self._detail = ""
        self._prepare()

    def _prepare(self) -> None:
        mode = self.requested_backend
        if mode not in {"auto", "ram", "cuda", "mmap"}:
            raise ValueError(f"{self.name}: invalid dense-search backend {mode!r}")

        if mode == "cuda":
            if self._try_cuda():
                return
            self._detail = "CUDA requested but unavailable/failed; fell back to RAM/mmap"
            mode = "auto"

        if mode in {"auto", "ram"}:
            required = self.rows * self.dim * np.dtype(np.float32).itemsize
            available = _available_memory_bytes()
            # Keep a healthy safety reserve: either 2 GiB or another copy of
            # the bank, whichever is larger. Unknown-memory hosts still permit
            # RAM for sub-1.5-GiB banks; both AIC visual banks fit this bound.
            reserve = max(2 * 1024**3, required)
            should_try = mode == "ram" or available is None or available > required + reserve
            if should_try:
                started = time.perf_counter()
                try:
                    self._ram = np.ascontiguousarray(self.features, dtype=np.float32)
                    self.backend = "ram"
                    self._warm_seconds = time.perf_counter() - started
                    self._detail = "one-time fp32 materialization; exact exhaustive search"
                    return
                except (MemoryError, OSError) as exc:
                    self._ram = None
                    self._detail = f"RAM materialization failed: {exc}; using mmap"
                    if mode == "ram":
                        raise
            elif available is not None:
                self._detail = (
                    f"RAM safety gate: need ~{required/1024**3:.2f} GiB + reserve; "
                    f"available ~{available/1024**3:.2f} GiB"
                )

        self.backend = "mmap"

    def _try_cuda(self) -> bool:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            required = self.rows * self.dim * np.dtype(np.float16).itemsize
            free_bytes, _ = torch.cuda.mem_get_info()
            # Retain >=2 GiB and >=45% of current free VRAM for text/VLM models.
            reserve = max(2 * 1024**3, int(free_bytes * 0.45))
            if required + reserve > free_bytes:
                self._detail = (
                    f"CUDA bank requires {required/1024**3:.2f} GiB, "
                    f"free {free_bytes/1024**3:.2f} GiB; preserving model headroom"
                )
                return False
            started = time.perf_counter()
            # Copy in native fp16 when possible; exact rankings can differ by a
            # tiny tie-level amount versus fp32, so CUDA is explicit opt-in.
            host = np.asarray(self.features, dtype=np.float16)
            self._cuda = torch.from_numpy(host).to(device="cuda", dtype=torch.float16)
            self._torch = torch
            self.backend = "cuda"
            self._warm_seconds = time.perf_counter() - started
            self._detail = "resident fp16 CUDA bank; exhaustive torch matmul/topk"
            return True
        except Exception as exc:
            self._cuda = None
            self._torch = None
            self._detail = f"CUDA initialization failed: {exc}"
            return False

    @property
    def status(self) -> DenseSearchStatus:
        if self.backend == "ram" and self._ram is not None:
            dtype = str(self._ram.dtype)
            bytes_used = self._ram.nbytes
        elif self.backend == "cuda" and self._cuda is not None:
            dtype = str(self._cuda.dtype).replace("torch.", "")
            bytes_used = int(self._cuda.numel() * self._cuda.element_size())
        else:
            dtype = str(self.features.dtype)
            bytes_used = 0
        return DenseSearchStatus(
            backend=self.backend,
            rows=self.rows,
            dim=self.dim,
            source_dtype=str(self.features.dtype),
            resident_dtype=dtype,
            resident_mebibytes=bytes_used / 1024**2,
            warm_seconds=self._warm_seconds,
            detail=self._detail,
        )

    def score(self, query_vectors: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"{self.name}: query shape {q.shape} incompatible with dim={self.dim}")

        if self.backend == "ram" and self._ram is not None:
            # Return B x N to match event-score matrix conventions.
            return (self._ram @ q.T).T.astype(np.float32, copy=False)

        if self.backend == "cuda" and self._cuda is not None and self._torch is not None:
            torch = self._torch
            with torch.inference_mode():
                tq = torch.from_numpy(q).to(device="cuda", dtype=torch.float16)
                scores = tq @ self._cuda.T
                return scores.float().cpu().numpy().astype(np.float32, copy=False)

        out = np.empty((q.shape[0], self.rows), dtype=np.float32)
        for start in range(0, self.rows, self.chunk_size):
            end = min(start + self.chunk_size, self.rows)
            block = np.asarray(self.features[start:end], dtype=np.float32)
            out[:, start:end] = (block @ q.T).T
        return out

    @staticmethod
    def top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
        values = np.asarray(scores)
        if values.ndim != 1:
            raise ValueError("top_indices expects one score vector")
        k = min(max(1, int(top_k)), values.shape[0])
        if k >= values.shape[0]:
            return np.argsort(values)[::-1]
        idx = np.argpartition(values, -k)[-k:]
        return idx[np.argsort(values[idx])[::-1]]

    def topk(self, query_vectors: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        k = min(max(1, int(top_k)), self.rows)

        # CUDA can avoid transferring the entire BxN score matrix for normal
        # top-k searches. EventRetriever intentionally uses score() because it
        # needs all event/frame scores for temporal assembly.
        if self.backend == "cuda" and self._cuda is not None and self._torch is not None:
            torch = self._torch
            with torch.inference_mode():
                tq = torch.from_numpy(q).to(device="cuda", dtype=torch.float16)
                scores = tq @ self._cuda.T
                values, indices = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
                return (
                    indices.cpu().numpy().astype(np.int64, copy=False),
                    values.float().cpu().numpy().astype(np.float32, copy=False),
                )

        all_scores = self.score(q)
        indices = np.empty((q.shape[0], k), dtype=np.int64)
        values = np.empty((q.shape[0], k), dtype=np.float32)
        for i in range(q.shape[0]):
            idx = self.top_indices(all_scores[i], k)
            indices[i] = idx
            values[i] = all_scores[i, idx]
        return indices, values

    def vector(self, row_index: int, *, normalize: bool = True) -> np.ndarray:
        idx = int(row_index)
        if idx < 0 or idx >= self.rows:
            raise IndexError(idx)
        if self.backend == "ram" and self._ram is not None:
            vec = self._ram[idx].copy()
        else:
            vec = np.asarray(self.features[idx], dtype=np.float32).copy()
        if normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
        return vec
