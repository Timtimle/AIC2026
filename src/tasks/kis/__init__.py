"""Textual KIS task package.

Lightweight helpers stay importable without loading PyTorch/open_clip. The heavy
`KISPipeline` is imported lazily so mapping/evaluation utilities can be tested
on machines that do not have retrieval dependencies installed yet.
"""
from __future__ import annotations

from .config import KISConfig
from .metadata import FrameMappingResolver
from .routing import QueryRoute, route_query

__all__ = [
    "KISConfig",
    "KISPipeline",
    "FrameMappingResolver",
    "QueryRoute",
    "route_query",
]


def __getattr__(name: str):
    if name == "KISPipeline":
        from .pipeline import KISPipeline

        return KISPipeline
    raise AttributeError(name)
