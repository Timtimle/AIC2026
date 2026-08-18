from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import OpenAI

from .schemas import TrakeDecomposition, TrakeEvent


_ALLOWED_MODALITIES = {"visual", "object", "ocr", "asr"}
_TEMPORAL_MARKERS = (
    " then ", " afterward ", " afterwards ", " after that ", " next ",
    " later ", " finally ", " meanwhile ", " subsequently ",
    " sau đó ", " tiếp theo ", " rồi ", " cuối cùng ", " sau khi ",
)


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _normalize_modalities(value: Any) -> list[str]:
    if not isinstance(value, list):
        return ["visual"]

    output: list[str] = []
    for item in value:
        name = str(item).strip().lower()
        if name in _ALLOWED_MODALITIES and name not in output:
            output.append(name)
    return output or ["visual"]


def _normalize_object_constraints(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    output: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, dict):
            continue
        label = _clean_text(raw.get("label"))
        if not label:
            continue

        mode = str(raw.get("count_mode", "presence")).strip().lower()
        if mode not in {"presence", "exact", "min", "max"}:
            mode = "presence"

        count_raw = raw.get("count")
        count: int | None = None
        if count_raw is not None:
            try:
                count = int(count_raw)
                if count < 0:
                    count = None
            except (TypeError, ValueError):
                count = None
        if count is None:
            mode = "presence"

        output.append({"label": label, "count": count, "count_mode": mode})

    dedup: dict[tuple[str, int | None, str], dict[str, Any]] = {}
    for item in output:
        key = (item["label"].casefold(), item["count"], item["count_mode"])
        dedup[key] = item
    return list(dedup.values())


def _expected_min_events(query: str) -> int:
    normalized = f" {_clean_text(query).casefold()} "
    marker_count = sum(normalized.count(marker) for marker in _TEMPORAL_MARKERS)
    return max(1, min(8, marker_count + 1))


_TRAKE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query_english": {"type": "string"},
        "context": {"type": "string"},
        "events": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "anchor": {"type": "string"},
                    "visual": {"type": "string"},
                    "focus": {"type": "string"},
                    "modalities": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["visual", "object", "ocr", "asr"],
                        },
                    },
                    "ocr_text": {"type": "string"},
                    "asr_text": {"type": "string"},
                    "objects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "label": {"type": "string"},
                                "count": {"type": ["integer", "null"]},
                                "count_mode": {
                                    "type": "string",
                                    "enum": ["presence", "exact", "min", "max"],
                                },
                            },
                            "required": ["label", "count", "count_mode"],
                        },
                    },
                },
                "required": ["anchor", "visual", "focus", "modalities", "ocr_text", "asr_text", "objects"],
            },
        },
    },
    "required": ["query_english", "context", "events"],
}


class TrakeDecomposer:
    """Use one strong OpenAI call to translate (if needed), decompose and rewrite TRAKE events."""

    def __init__(self, retrieval_engine, model_id: str | None = None):
        self.retrieval = retrieval_engine
        self.model_id = model_id or os.getenv("TRAKE_OPENAI_MODEL", "gpt-5.6-sol")
        self.reasoning_effort = os.getenv("TRAKE_OPENAI_REASONING", "low")
        self.max_attempts = max(1, int(os.getenv("TRAKE_DECOMPOSE_MAX_ATTEMPTS", "2")))
        self.client = OpenAI()
        self.last_usage: dict[str, int] = {}
        self.last_attempts = 0

    @staticmethod
    def _instructions() -> str:
        return (
            "You are the query-understanding stage of a TRAKE temporal video retrieval system. "
            "The input may be Vietnamese or English. Convert the full narrative to faithful English "
            "and decompose it into ordered, temporally distinct events. Never add facts. Never invent "
            "people, audiences, locations, objects, actions, text, speech, counts, attributes, or relations. "
            "Preserve the source event order exactly. Temporal connectors such as then, afterward, next, "
            "later, finally, before, and their Vietnamese equivalents normally indicate separate events "
            "when they connect distinct actions. Do not merge distinct sequential actions into one event. "
            "Do not over-split a single atomic action. Resolve pronouns only from explicit source facts so "
            "each event is independently searchable.\n\n"
            "query_english: faithful English rendering of the whole source narrative, not a summary.\n"
            "context: short shared context using explicit facts only.\n"
            "For each event:\n"
            "- anchor: faithful English description of only this event.\n"
            "- visual: image-retrieval phrasing based on visible evidence likely to appear in a keyframe; "
            "do not require an actor to be fully visible when the source action can be shown by hands/objects.\n"
            "- focus: short discriminative visual query preserving the key action and objects.\n"
            "- modalities: choose from visual, object, ocr, asr. Use ocr only for explicitly important visible "
            "written text, asr only for explicitly important spoken/audio content, and object for concrete "
            "detectable objects or explicit counts. visual is normally included for visible events.\n"
            "- ocr_text: if OCR is important, preserve the literal visible wording from the SOURCE query in its "
            "original language/script when explicitly given; otherwise use an empty string. Never translate or "
            "invent visible text.\n"
            "- asr_text: if spoken/audio wording is explicitly important, preserve the literal source wording in "
            "its original language when given; otherwise use an empty string. Never invent speech.\n"
            "- objects: detector-style physical object constraints only. Use generic physical categories; "
            "do not encode color, gender, clothing, action, scene, or relation as an object label. Count is "
            "an integer only when explicitly stated; otherwise null with count_mode=presence."
        )

    def _call_api(self, query_original: str, retry_note: str | None = None) -> dict[str, Any]:
        user_input = f"TRAKE QUERY:\n{query_original}"
        if retry_note:
            user_input += f"\n\nVALIDATION NOTE:\n{retry_note}"

        response = self.client.responses.create(
            model=self.model_id,
            reasoning={"effort": self.reasoning_effort},
            instructions=self._instructions(),
            input=user_input,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "trake_decomposition",
                    "strict": True,
                    "schema": _TRAKE_JSON_SCHEMA,
                },
                "verbosity": "low",
            },
            store=False,
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {
                "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            details = getattr(usage, "output_tokens_details", None)
            if details is not None:
                self.last_usage["reasoning_tokens"] = int(
                    getattr(details, "reasoning_tokens", 0) or 0
                )

        raw = _clean_text(response.output_text)
        if not raw:
            raise RuntimeError("OpenAI TRAKE decomposer returned empty output")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Structured output was not valid JSON: {raw}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("OpenAI TRAKE decomposer returned a non-object JSON value")
        return parsed

    def _validated_generate(self, query_original: str) -> dict[str, Any]:
        expected_min = _expected_min_events(query_original)
        retry_note: str | None = None
        last_parsed: dict[str, Any] | None = None

        for attempt in range(1, self.max_attempts + 1):
            self.last_attempts = attempt
            parsed = self._call_api(query_original, retry_note)
            last_parsed = parsed
            events = parsed.get("events")
            event_count = len(events) if isinstance(events, list) else 0

            if event_count >= expected_min:
                return parsed

            if attempt < self.max_attempts:
                retry_note = (
                    f"The source contains enough explicit temporal transitions to require at least "
                    f"{expected_min} ordered events, but the previous decomposition produced only "
                    f"{event_count}. Re-read the source and keep each distinct sequential action separate."
                )

        assert last_parsed is not None
        actual = len(last_parsed.get("events", [])) if isinstance(last_parsed.get("events"), list) else 0
        raise RuntimeError(
            f"TRAKE decomposition failed temporal validation: expected at least {expected_min} "
            f"events from explicit temporal transitions, got {actual}."
        )

    def decompose(self, query_original: str) -> TrakeDecomposition:
        query_original = _clean_text(query_original)
        if not query_original:
            raise ValueError("TRAKE query must not be empty")

        parsed = self._validated_generate(query_original)
        query_english = _clean_text(parsed.get("query_english")) or query_original
        context = _clean_text(parsed.get("context"))
        raw_events = parsed.get("events")
        if not isinstance(raw_events, list) or not raw_events:
            raise RuntimeError("TRAKE decomposer returned no events")

        events: list[TrakeEvent] = []
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            anchor = _clean_text(raw.get("anchor"))
            if not anchor:
                continue
            visual = _clean_text(raw.get("visual")) or anchor
            focus = _clean_text(raw.get("focus")) or anchor
            events.append(
                TrakeEvent(
                    event_id=f"E{len(events) + 1}",
                    anchor=anchor,
                    visual=visual,
                    focus=focus,
                    modalities=_normalize_modalities(raw.get("modalities")),
                    objects=_normalize_object_constraints(raw.get("objects")),
                    ocr_text=_clean_text(raw.get("ocr_text")),
                    asr_text=_clean_text(raw.get("asr_text")),
                )
            )

        if not events:
            raise RuntimeError("TRAKE decomposer produced only invalid events")

        return TrakeDecomposition(
            query_original=query_original,
            query_english=query_english,
            translation_provider="openai_multilingual",
            context=context,
            events=events,
            decomposer_model=self.model_id,
            decomposer_usage=dict(self.last_usage),
            decomposer_attempts=self.last_attempts,
        )
