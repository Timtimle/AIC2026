from __future__ import annotations

from .config import TrakeConfig
from .schemas import TrakeDecomposition, TrakeEvent

__all__ = [
    "TrakeConfig",
    "TrakeDecomposition",
    "TrakeEvent",
    "TrakePipeline",
]


def __getattr__(name: str):
    if name == "TrakePipeline":
        from .pipeline import TrakePipeline

        return TrakePipeline
    raise AttributeError(name)
