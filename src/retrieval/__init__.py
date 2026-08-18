from __future__ import annotations

from .config import RetrievalConfig

__all__ = ["RetrievalConfig", "RetrievalEngine"]


def __getattr__(name: str):
    # Keep the package lightweight for KIS, which imports retrieval submodules
    # directly and does not need the full engine/object stack.
    if name == "RetrievalEngine":
        from .engine import RetrievalEngine

        return RetrievalEngine
    raise AttributeError(name)
