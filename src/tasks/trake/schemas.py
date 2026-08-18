from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class TrakeEvent:
    event_id: str
    anchor: str
    visual: str
    focus: str
    modalities: list[str] = field(default_factory=lambda: ["visual"])
    objects: list[dict[str, Any]] = field(default_factory=list)
    ocr_text: str = ""
    asr_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrakeDecomposition:
    query_original: str
    query_english: str
    translation_provider: str | None
    context: str
    events: list[TrakeEvent]
    decomposer_model: str
    decomposer_usage: dict[str, int] = field(default_factory=dict)
    decomposer_attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_original": self.query_original,
            "query_english": self.query_english,
            "translation_provider": self.translation_provider,
            "context": self.context,
            "events": [event.to_dict() for event in self.events],
            "decomposer_model": self.decomposer_model,
            "decomposer_usage": dict(self.decomposer_usage),
            "decomposer_attempts": self.decomposer_attempts,
        }
