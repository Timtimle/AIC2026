#!/usr/bin/env python
"""Pure scoring and regression-gate primitives for the AIC2026 eval harness.

This module intentionally has no dependency on the retrieval pipelines.  The
runner is responsible for adapting pipeline output into the small, versioned
data structures defined here.  Keeping scoring separate makes the baseline
auditable and lets unit tests exercise every gate without loading a model.
"""

from __future__ import annotations

import copy
from fnmatch import fnmatchcase
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


OFFICIAL_CUTOFFS = (1, 5, 20, 50, 100)
CUTOFFS = OFFICIAL_CUTOFFS
SNAPSHOT_SCHEMA_VERSION = "aic2026-eval-snapshot/v1"
GATE_REPORT_SCHEMA_VERSION = "aic2026-eval-gate-report/v1"
WAIVER_SCHEMA_VERSION = "aic2026-eval-waivers/v1"
FINGERPRINT_VERSION = "canonical-json-v1"

STATUS_EXIT_CODES = {
    "PASS": 0,
    "PASS_WITH_WAIVERS": 0,
    "FAIL": 1,
    "INCOMPLETE": 2,
    "INCOMPARABLE": 3,
    "INCONCLUSIVE": 4,
    "ERROR": 5,
}

DEFAULT_GATE_POLICY: dict[str, Any] = {
    "schema_version": "aic2026-eval-gate-policy/v1",
    "quality_epsilon": 1e-12,
    "latency": {
        "enabled": True,
        "require_environment_compatibility": True,
        "excluded_scopes": ["remote", "mixed"],
        "percentiles": {
            "p50": {"relative": 0.10, "absolute_seconds": 0.10},
            "p95": {"relative": 0.15, "absolute_seconds": 0.50},
        },
    },
    "waivers": {
        "enabled": True,
        "minimum_reason_length": 20,
        "require_benefit": True,
    },
}


def canonical_json(value: Any) -> str:
    """Return the stable UTF-8 JSON representation used by all fingerprints."""

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def fingerprint(value: Any) -> str:
    """Return a version-labelled SHA-256 digest of canonical JSON."""

    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{FINGERPRINT_VERSION}:sha256:{digest}"


def snapshot_fingerprint(snapshot: Mapping[str, Any]) -> str:
    """Fingerprint an exact snapshot while ignoring self-referential fields."""

    payload = copy.deepcopy(dict(snapshot))
    payload.pop("snapshot_fingerprint", None)
    return fingerprint(payload)


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Write canonical, pretty JSON atomically in the destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination


def normalize_video_id(value: Any) -> str:
    """Normalize an AIC video identifier for equality checks."""

    text = " ".join(str(value or "").strip().split())
    text = re.split(r"[\\/]", text)[-1]
    text = re.sub(r"\.(?:mp4|mkv|avi|mov)$", "", text, flags=re.IGNORECASE)
    return text.upper()


def normalize_keyframe_id(value: Any) -> str | None:
    """Normalize zero-padded numeric keyframes without inventing padding."""

    normalized = _normalized_identifier(value)
    return str(normalized[1]) if normalized is not None else None


def normalize_text(value: Any) -> str:
    """Accent-, case-, punctuation-, and whitespace-insensitive answer text."""

    text = str(value or "").casefold().replace("đ", "d")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("M"))
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    return " ".join(text.split())


def answer_tokens(value: Any) -> list[str]:
    return normalize_text(value).split()


def token_f1(prediction: Any, reference: Any) -> float:
    """SQuAD-style bag-of-tokens F1 after AIC answer normalization."""

    pred = answer_tokens(prediction)
    ref = answer_tokens(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2.0 * precision * recall / (precision + recall)


def exact_answer_correct(prediction: Any, aliases: Iterable[Any]) -> bool:
    pred = normalize_text(prediction)
    return any(pred == normalize_text(alias) for alias in aliases)


def best_token_f1(prediction: Any, aliases: Iterable[Any]) -> float:
    alias_list = list(aliases)
    return max((token_f1(prediction, alias) for alias in alias_list), default=0.0)


def _concept_phrases(concept: Any) -> list[str]:
    if isinstance(concept, Mapping):
        raw = concept.get("phrases", concept.get("aliases", []))
    else:
        raw = concept
    if isinstance(raw, str):
        raw = [raw]
    return [normalize_text(value) for value in (raw or []) if normalize_text(value)]


def concept_coverage(prediction: Any, concepts: Iterable[Any]) -> dict[str, Any]:
    """Score deterministic semantic concepts as normalized phrase containment.

    Each concept is either a list of interchangeable phrases or a mapping with
    ``phrases``/``aliases``.  A concept is satisfied when any complete phrase
    occurs on token boundaries in the prediction.
    """

    normalized = normalize_text(prediction)
    padded = f" {normalized} "
    details: list[dict[str, Any]] = []
    for index, concept in enumerate(concepts):
        phrases = _concept_phrases(concept)
        matched = next((phrase for phrase in phrases if f" {phrase} " in padded), None)
        concept_id = (
            str(concept.get("id", index)) if isinstance(concept, Mapping) else str(index)
        )
        details.append(
            {
                "concept_id": concept_id,
                "matched": matched is not None,
                "matched_phrase": matched,
                "accepted_phrases": phrases,
            }
        )
    matched_count = sum(int(row["matched"]) for row in details)
    total = len(details)
    return {
        "matched_count": matched_count,
        "total_count": total,
        "coverage": matched_count / total if total else None,
        "details": details,
    }


def score_qa_answer(
    prediction: Any,
    aliases: Iterable[Any],
    concepts: Iterable[Any] = (),
    *,
    semantic_threshold: float = 1.0,
) -> dict[str, Any]:
    aliases = list(aliases)
    semantic = concept_coverage(prediction, concepts)
    exact = exact_answer_correct(prediction, aliases)
    coverage = semantic["coverage"]
    semantic_correct = exact or (
        coverage is not None and coverage + 1e-12 >= float(semantic_threshold)
    )
    return {
        "prediction_normalized": normalize_text(prediction),
        "exact_correct": exact,
        "token_f1": best_token_f1(prediction, aliases),
        "semantic_correct": semantic_correct,
        "semantic_threshold": float(semantic_threshold),
        "concepts": semantic,
    }


def percentile(values: Iterable[float], quantile: float) -> float | None:
    """Linear-interpolated percentile (NumPy's default definition)."""

    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    clean = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not clean:
        return None
    position = (len(clean) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return clean[lower]
    weight = position - lower
    return clean[lower] * (1.0 - weight) + clean[upper] * weight


def summarize_latency(values: Iterable[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(clean),
        "mean": sum(clean) / len(clean),
        "p50": percentile(clean, 0.50),
        "p95": percentile(clean, 0.95),
        "max": max(clean),
    }


def flatten_numeric_mapping(
    value: Mapping[str, Any], prefix: str = ""
) -> dict[str, float]:
    """Flatten nested stage timing dictionaries, ignoring bools/non-numbers."""

    result: dict[str, float] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            result.update(flatten_numeric_mapping(item, name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            number = float(item)
            if math.isfinite(number):
                result[name] = number
    return result


def aggregate_stage_timings(
    samples: Iterable[Mapping[str, Any]], *, scope: str = "local"
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for sample in samples:
        for stage, value in flatten_numeric_mapping(sample).items():
            grouped.setdefault(stage, []).append(value)
    return {
        stage: {**summarize_latency(values), "scope": scope}
        for stage, values in sorted(grouped.items())
    }


def summarize_timings(
    samples: Iterable[Mapping[str, Any]], *, scope: str = "local"
) -> dict[str, dict[str, Any]]:
    """Runner-facing alias for stage timing aggregation."""

    return aggregate_stage_timings(samples, scope=scope)


def first_relevant_rank(
    results: Iterable[Mapping[str, Any]],
    predicate: Callable[[Mapping[str, Any]], bool],
) -> int | None:
    for rank, row in enumerate(results, start=1):
        if predicate(row):
            return rank
    return None


def video_rank(
    results: Iterable[Mapping[str, Any]],
    ground_truth_video_id: Any,
    *,
    unique_videos: bool = False,
) -> int | None:
    target = normalize_video_id(ground_truth_video_id)
    seen: set[str] = set()
    rank = 0
    for row in results:
        video_id = normalize_video_id(
            row.get("video_id", row.get("video", row.get("video_name")))
        )
        if unique_videos and video_id in seen:
            continue
        seen.add(video_id)
        rank += 1
        if video_id == target:
            return rank
    return None


def rank_of_video(
    results: Iterable[Mapping[str, Any]],
    ground_truth_video_id: Any,
    *,
    unique_videos: bool = False,
) -> int | None:
    return video_rank(results, ground_truth_video_id, unique_videos=unique_videos)


def recall_flags(
    rank: int | None, cutoffs: Sequence[int] = OFFICIAL_CUTOFFS
) -> dict[str, int]:
    return {f"recall@{int(k)}": int(rank is not None and rank <= int(k)) for k in cutoffs}


def aggregate_recall(
    ranks: Iterable[int | None], cutoffs: Sequence[int] = OFFICIAL_CUTOFFS
) -> dict[str, dict[str, Any]]:
    rank_list = list(ranks)
    denominator = len(rank_list)
    return {
        f"recall@{int(k)}": {
            "value": sum(int(rank is not None and rank <= k) for rank in rank_list)
            / denominator
            if denominator
            else None,
            "hit_count": sum(
                int(rank is not None and rank <= k) for rank in rank_list
            ),
            "denominator": denominator,
            "kind": "quality",
            "direction": "higher",
            "protected": denominator > 0,
        }
        for k in cutoffs
    }


def _normalized_identifier(value: Any) -> tuple[str, Any] | None:
    if value is None or value == "":
        return None
    text = str(value).strip()
    try:
        return ("int", int(text))
    except (TypeError, ValueError):
        return ("str", text.casefold())


def _row_value(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if row.get(key) is not None and row.get(key) != "":
            return row.get(key)
    return None


def _accepted_ids(spec: Mapping[str, Any], keys: Sequence[str]) -> set[tuple[str, Any]]:
    values: Any = []
    for key in keys:
        if key in spec:
            values = spec.get(key) or []
            break
    if isinstance(values, (str, int, float)):
        values = [values]
    return {item for value in values if (item := _normalized_identifier(value)) is not None}


def _has_explicit_evidence(spec: Mapping[str, Any]) -> bool:
    if spec.get("frames"):
        return True
    return any(
        bool(spec.get(key))
        for key in (
            "accepted_keyframe_ids",
            "gt_keyframe_ids",
            "keyframe_ids",
            "accepted_frame_ids",
            "gt_frame_ids",
            "frame_ids",
            "accepted_frame_ranges",
            "gt_frame_ranges",
        )
    ) or any(
        spec.get(key) is not None
        for key in ("keyframe_id", "frame_id", "frame_start", "frame_end")
    )


def _event_evidence(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if "evidence_ground_truth" in event:
        nested = event.get("evidence_ground_truth")
        return nested if isinstance(nested, Mapping) and _has_explicit_evidence(nested) else None
    return event if _has_explicit_evidence(event) else None


def evidence_matches(row: Mapping[str, Any], ground_truth: Mapping[str, Any]) -> bool:
    """Match a result against explicit video/keyframe/original-frame evidence GT."""

    nested = ground_truth.get("evidence_ground_truth")
    if "evidence_ground_truth" in ground_truth:
        return isinstance(nested, Mapping) and evidence_matches(row, nested)
    frames = ground_truth.get("frames")
    if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)):
        return any(
            isinstance(expected, Mapping) and evidence_matches(row, expected)
            for expected in frames
        )

    gt_video = ground_truth.get("video_id", ground_truth.get("gt_video_id"))
    if gt_video and normalize_video_id(
        _row_value(row, ("video_id", "video", "video_name"))
    ) != normalize_video_id(gt_video):
        return False

    accepted_keyframes = _accepted_ids(
        ground_truth, ("accepted_keyframe_ids", "gt_keyframe_ids", "keyframe_ids")
    )
    accepted_frames = _accepted_ids(
        ground_truth, ("accepted_frame_ids", "gt_frame_ids", "frame_ids")
    )
    ranges = ground_truth.get(
        "accepted_frame_ranges", ground_truth.get("gt_frame_ranges", [])
    ) or []

    keyframe = _normalized_identifier(
        _row_value(row, ("keyframe_id", "keyframe", "keyframe_index"))
    )
    frame_raw = _row_value(
        row, ("frame_id", "original_frame_id", "original_frame", "frame_index", "frame_idx")
    )
    frame = _normalized_identifier(frame_raw)
    direct_keyframe = _normalized_identifier(ground_truth.get("keyframe_id"))
    direct_frame = _normalized_identifier(ground_truth.get("frame_id"))
    if direct_keyframe is not None:
        accepted_keyframes.add(direct_keyframe)
    if direct_frame is not None:
        accepted_frames.add(direct_frame)
    direct_start = ground_truth.get("frame_start")
    direct_end = ground_truth.get("frame_end")
    if direct_start is not None or direct_end is not None:
        ranges = list(ranges) + [
            [
                direct_start if direct_start is not None else direct_end,
                direct_end if direct_end is not None else direct_start,
            ]
        ]
    annotated = bool(accepted_keyframes or accepted_frames or ranges)
    if not annotated:
        return False
    if keyframe is not None and keyframe in accepted_keyframes:
        return True
    if frame is not None and frame in accepted_frames:
        return True
    try:
        frame_number = int(frame_raw) if frame_raw is not None else None
    except (TypeError, ValueError):
        frame_number = None
    for accepted_range in ranges:
        if isinstance(accepted_range, Mapping):
            start = accepted_range.get("start", accepted_range.get("start_frame"))
            end = accepted_range.get("end", accepted_range.get("end_frame", start))
        else:
            start, end = accepted_range
        if frame_number is not None and int(start) <= frame_number <= int(end):
            return True
    return False


def evidence_rank(
    rows: Iterable[Mapping[str, Any]], ground_truth: Mapping[str, Any]
) -> int | None:
    return first_relevant_rank(rows, lambda row: evidence_matches(row, ground_truth))


def frame_matches(row: Mapping[str, Any], ground_truth: Mapping[str, Any]) -> bool:
    """Runner-facing name for explicit evidence-frame matching."""

    return evidence_matches(row, ground_truth)


def _event_candidates(
    sequence: Sequence[Mapping[str, Any]], event: Mapping[str, Any], ordinal: int
) -> list[tuple[int, Mapping[str, Any]]]:
    event_id = _normalized_identifier(event.get("event_id", event.get("id")))
    event_index = _normalized_identifier(event.get("event_index"))
    if event_id is not None:
        matched = [
            (index, row)
            for index, row in enumerate(sequence)
            if _normalized_identifier(row.get("event_id", row.get("id"))) == event_id
        ]
        if matched:
            return matched
    if event_index is not None:
        matched = [
            (index, row)
            for index, row in enumerate(sequence)
            if _normalized_identifier(row.get("event_index")) == event_index
        ]
        if matched:
            return matched
    try:
        fallback_ordinal = int(event.get("canonical_ordinal", ordinal))
    except (TypeError, ValueError):
        fallback_ordinal = ordinal
    return (
        [(fallback_ordinal, sequence[fallback_ordinal])]
        if 0 <= fallback_ordinal < len(sequence)
        else []
    )


def score_trake_sequence(
    sequence: Sequence[Mapping[str, Any]],
    event_ground_truth: Sequence[Mapping[str, Any]],
    *,
    video_id: Any = None,
) -> dict[str, Any]:
    """Score selected TRAKE frames for annotated events in one video result."""

    details: list[dict[str, Any]] = []
    selected_positions: list[int] = []
    unannotated = 0
    for ordinal, event in enumerate(event_ground_truth):
        event_spec = _event_evidence(event)
        if event_spec is None:
            unannotated += 1
            continue
        candidates = _event_candidates(sequence, event, ordinal)
        correct_position: int | None = None
        for position, raw_row in candidates:
            row = dict(raw_row)
            if video_id is not None and not row.get("video_id"):
                row["video_id"] = video_id
            match_spec = dict(event_spec)
            if video_id is not None and not match_spec.get("video_id") and not match_spec.get("gt_video_id") and not match_spec.get("frames"):
                match_spec["gt_video_id"] = video_id
            if evidence_matches(row, match_spec):
                correct_position = position
                break
        if correct_position is not None:
            selected_positions.append(correct_position)
        details.append(
            {
                "event_id": str(event.get("event_id", event.get("id", ordinal))),
                "correct": correct_position is not None,
                "sequence_position": correct_position,
                "candidate_count": len(candidates),
            }
        )
    annotated = len(details)
    hit_count = sum(int(detail["correct"]) for detail in details)
    order_correct = len(selected_positions) == annotated and all(
        left < right for left, right in zip(selected_positions, selected_positions[1:])
    )
    return {
        "canonical_event_count": len(event_ground_truth),
        "annotated_event_count": annotated,
        "unannotated_event_count": unannotated,
        "event_hit_count": hit_count,
        "event_frame_accuracy": hit_count / annotated if annotated else None,
        "all_events_correct": hit_count == annotated if annotated else None,
        "event_order_correct": order_correct if annotated else None,
        "details": details,
    }


def score_trake_results(
    results: Sequence[Mapping[str, Any]],
    ground_truth_video_id: Any,
    event_ground_truth: Sequence[Mapping[str, Any]] = (),
    *,
    cutoffs: Sequence[int] = OFFICIAL_CUTOFFS,
) -> dict[str, Any]:
    """Score TRAKE target-video retrieval plus event/frame correctness by K."""

    target = normalize_video_id(ground_truth_video_id)
    rank = video_rank(results, target, unique_videos=True)
    unique_results: list[Mapping[str, Any]] = []
    seen_videos: set[str] = set()
    for row in results:
        row_video = normalize_video_id(
            _row_value(row, ("video_id", "video", "video_name"))
        )
        if row_video in seen_videos:
            continue
        seen_videos.add(row_video)
        unique_results.append(row)
    target_rows = [
        (index, row)
        for index, row in enumerate(unique_results, start=1)
        if normalize_video_id(_row_value(row, ("video_id", "video", "video_name")))
        == target
    ]
    sequence_scores = [
        (result_rank, score_trake_sequence(row.get("sequence", []) or [], event_ground_truth, video_id=target))
        for result_rank, row in target_rows
    ]
    per_cutoff: dict[str, Any] = {}
    for cutoff in cutoffs:
        eligible = [score for result_rank, score in sequence_scores if result_rank <= cutoff]
        event_count = sum(
            int(_event_evidence(event) is not None) for event in event_ground_truth
        )
        best_hits = max((score["event_hit_count"] for score in eligible), default=0)
        per_cutoff[f"recall@{cutoff}"] = int(rank is not None and rank <= cutoff)
        per_cutoff[f"event_frame_recall@{cutoff}"] = (
            best_hits / event_count if event_count else None
        )
        per_cutoff[f"sequence_frame_recall@{cutoff}"] = (
            int(
                any(
                    score["all_events_correct"] and score["event_order_correct"]
                    for score in eligible
                )
            )
            if event_count
            else None
        )
    return {
        "video_rank": rank,
        "event_ground_truth_available": any(
            _event_evidence(event) is not None for event in event_ground_truth
        ),
        "by_cutoff": per_cutoff,
        "target_sequences": [
            {"result_rank": result_rank, **score}
            for result_rank, score in sequence_scores
        ],
    }


def quality_metric(
    value: float | int | None,
    *,
    hit_count: int | None = None,
    denominator: int | None = None,
    protected: bool = True,
    direction: str = "higher",
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "value": value,
        "kind": "quality",
        "direction": direction,
        "protected": bool(protected),
    }
    if hit_count is not None:
        result["hit_count"] = int(hit_count)
    if denominator is not None:
        result["denominator"] = int(denominator)
    return result


def answer_scores(
    prediction: Any,
    aliases: Iterable[Any],
    concepts: Iterable[Any] = (),
    *,
    semantic_threshold: float = 1.0,
) -> dict[str, Any]:
    return score_qa_answer(
        prediction,
        aliases,
        concepts,
        semantic_threshold=semantic_threshold,
    )


def flatten_metrics(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested metric groups while preserving complete metric records."""

    result: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping) and "value" not in item:
            result.update(flatten_metrics(item, name))
        else:
            result[name] = copy.deepcopy(item)
    return result


def make_snapshot(
    *,
    suite_id: str,
    workload: Mapping[str, Any],
    protocol: Mapping[str, Any],
    indexes: Mapping[str, Any],
    models: Mapping[str, Any],
    environment: Mapping[str, Any],
    metrics: Mapping[str, Any],
    latencies: Mapping[str, Any],
    errors: Mapping[str, int],
    cases: Sequence[Mapping[str, Any]] = (),
    dataset: Mapping[str, Any] | None = None,
    created_at_utc: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a canonical comparison-ready snapshot."""

    created_at = created_at_utc or datetime.now(timezone.utc).isoformat()
    snapshot: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "created_at_utc": created_at,
        "suite": {
            "id": str(suite_id),
            "workload_fingerprint": fingerprint(workload),
            "workload": copy.deepcopy(dict(workload)),
        },
        "protocol": {
            "fingerprint": fingerprint(protocol),
            "configuration": copy.deepcopy(dict(protocol)),
        },
        "artifacts": {
            "dataset": {
                "fingerprint": fingerprint(dataset or {}),
                "inventory": copy.deepcopy(dict(dataset or {})),
            },
            "indexes": {
                "fingerprint": fingerprint(indexes),
                "inventory": copy.deepcopy(dict(indexes)),
            },
            "models": {
                "fingerprint": fingerprint(models),
                "inventory": copy.deepcopy(dict(models)),
            },
        },
        "environment": {
            "fingerprint": fingerprint(environment),
            "inventory": copy.deepcopy(dict(environment)),
        },
        "results": {
            "metrics": copy.deepcopy(dict(metrics)),
            "latencies": copy.deepcopy(dict(latencies)),
            "errors": {str(key): int(value) for key, value in errors.items()},
            "cases": copy.deepcopy(list(cases)),
        },
        "metadata": copy.deepcopy(dict(metadata or {})),
    }
    snapshot["snapshot_fingerprint"] = snapshot_fingerprint(snapshot)
    return snapshot


def _merge_policy(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_GATE_POLICY)
    if not policy:
        return merged

    def merge(target: dict[str, Any], source: Mapping[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, Mapping) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    merge(merged, policy)
    return merged


def _nested(snapshot: Mapping[str, Any], *keys: str) -> Any:
    value: Any = snapshot
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _metric_record(record: Any) -> dict[str, Any] | None:
    if isinstance(record, Mapping):
        if "value" not in record:
            return None
        result = dict(record)
    elif isinstance(record, (int, float)) and not isinstance(record, bool):
        result = {"value": float(record)}
    else:
        return None
    result.setdefault("kind", "quality")
    result.setdefault("direction", "higher")
    result.setdefault("protected", result["kind"] == "quality")
    return result


def _compatibility(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], policy: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], bool]:
    fields = [
        ("schema_version", ("schema_version",)),
        ("suite_id", ("suite", "id")),
        ("workload", ("suite", "workload_fingerprint")),
        ("protocol", ("protocol", "fingerprint")),
        ("dataset", ("artifacts", "dataset", "fingerprint")),
    ]
    checks: list[dict[str, Any]] = []
    compatible = True
    for name, path in fields:
        baseline_value = _nested(baseline, *path)
        candidate_value = _nested(candidate, *path)
        match = baseline_value is not None and baseline_value == candidate_value
        checks.append(
            {
                "field": name,
                "compatible": match,
                "baseline": baseline_value,
                "candidate": candidate_value,
            }
        )
        compatible &= match
    return checks, compatible


def _metric_improvement(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], metric_name: str
) -> float | None:
    baseline_record = _metric_record(
        (_nested(baseline, "results", "metrics") or {}).get(metric_name)
    )
    candidate_record = _metric_record(
        (_nested(candidate, "results", "metrics") or {}).get(metric_name)
    )
    if not baseline_record or not candidate_record:
        return None
    try:
        before, after = float(baseline_record["value"]), float(candidate_record["value"])
    except (TypeError, ValueError):
        return None
    direction = baseline_record.get("direction", "higher")
    return after - before if direction == "higher" else before - after


def _parse_datetime(value: Any) -> datetime | None:
    try:
        text = str(value).replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _waiver_for_issue(
    issue: Mapping[str, Any],
    waivers: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    policy: Mapping[str, Any],
    now: datetime,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    rejected: list[dict[str, Any]] = []
    waiver_policy = policy.get("waivers", {})
    if not waiver_policy.get("enabled", True) or not issue.get("waivable", False):
        return None, rejected
    baseline_hash = snapshot_fingerprint(baseline)
    candidate_hash = snapshot_fingerprint(candidate)
    for waiver in waivers:
        if waiver.get("metric") != issue.get("metric"):
            continue
        reasons: list[str] = []
        if not str(waiver.get("id", "")).strip():
            reasons.append("waiver id is required")
        if not str(waiver.get("owner", "")).strip():
            reasons.append("waiver owner is required")
        if waiver.get("baseline_snapshot_fingerprint") != baseline_hash:
            reasons.append("baseline snapshot fingerprint does not match")
        if waiver.get("candidate_snapshot_fingerprint") != candidate_hash:
            reasons.append("candidate snapshot fingerprint does not match")
        reason = str(waiver.get("reason", "")).strip()
        if len(reason) < int(waiver_policy.get("minimum_reason_length", 20)):
            reasons.append("reason is too short")
        expiry = _parse_datetime(waiver.get("expires_at_utc"))
        if expiry is None or expiry <= now:
            reasons.append("waiver is expired or has an invalid expiry")
        try:
            maximum = float(waiver["maximum_regression"])
            magnitude = float(issue.get("regression", math.inf))
            if magnitude > maximum + 1e-12:
                reasons.append("regression exceeds the waiver maximum")
        except (KeyError, TypeError, ValueError):
            reasons.append("maximum_regression is missing or invalid")
        benefit = waiver.get("required_benefit")
        if waiver_policy.get("require_benefit", True) and not isinstance(benefit, Mapping):
            reasons.append("a measured required_benefit is mandatory")
        elif isinstance(benefit, Mapping):
            benefit_metric = str(benefit.get("metric", ""))
            improvement = _metric_improvement(baseline, candidate, benefit_metric)
            try:
                minimum = float(benefit["minimum_improvement"])
            except (KeyError, TypeError, ValueError):
                minimum = math.inf
            if improvement is None or improvement + 1e-12 < minimum:
                reasons.append("required benefit was not achieved")
        if reasons:
            rejected.append(
                {"waiver_id": waiver.get("id"), "metric": issue.get("metric"), "reasons": reasons}
            )
            continue
        return copy.deepcopy(dict(waiver)), rejected
    return None, rejected


def compare_snapshots(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    policy: Mapping[str, Any] | None = None,
    waivers: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compare two snapshots and produce a machine-readable regression report."""

    effective_policy = _merge_policy(policy)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if isinstance(waivers, Mapping):
        waiver_schema = waivers.get("schema_version")
        waiver_list = list(waivers.get("waivers", []))
    else:
        waiver_schema = WAIVER_SCHEMA_VERSION
        waiver_list = list(waivers or [])

    report: dict[str, Any] = {
        "schema_version": GATE_REPORT_SCHEMA_VERSION,
        "baseline_snapshot_fingerprint": snapshot_fingerprint(baseline),
        "candidate_snapshot_fingerprint": snapshot_fingerprint(candidate),
        "compatibility": [],
        "quality": {"comparisons": []},
        "errors": {"comparisons": []},
        "latency": {"comparisons": [], "skipped": []},
        "regressions": [],
        "waivers_applied": [],
        "waivers_rejected": [],
        "system_deltas": {
            "indexes_changed": _nested(baseline, "artifacts", "indexes", "fingerprint")
            != _nested(candidate, "artifacts", "indexes", "fingerprint"),
            "models_changed": _nested(baseline, "artifacts", "models", "fingerprint")
            != _nested(candidate, "artifacts", "models", "fingerprint"),
            "environment_changed": _nested(baseline, "environment", "fingerprint")
            != _nested(candidate, "environment", "fingerprint"),
        },
    }
    integrity_checks: list[dict[str, Any]] = []
    for role, snapshot in (("baseline", baseline), ("candidate", candidate)):
        stored = snapshot.get("snapshot_fingerprint")
        recomputed = snapshot_fingerprint(snapshot)
        integrity_checks.append(
            {
                "snapshot": role,
                "valid": isinstance(stored, str) and stored == recomputed,
                "stored": stored,
                "recomputed": recomputed,
            }
        )
    report["snapshot_integrity"] = integrity_checks
    if not all(check["valid"] for check in integrity_checks):
        report.update(
            status="INCOMPLETE",
            exit_code=STATUS_EXIT_CODES["INCOMPLETE"],
            reason="a stored snapshot fingerprint is missing or does not match its content",
        )
        return report
    if waiver_list and waiver_schema != WAIVER_SCHEMA_VERSION:
        report.update(
            status="INCOMPLETE",
            exit_code=STATUS_EXIT_CODES["INCOMPLETE"],
            reason="unsupported waiver schema",
        )
        return report

    checks, compatible = _compatibility(baseline, candidate, effective_policy)
    report["compatibility"] = checks
    if not compatible:
        report.update(
            status="INCOMPARABLE",
            exit_code=STATUS_EXIT_CODES["INCOMPARABLE"],
            reason="workload, protocol, or retrieval artifacts differ",
        )
        return report

    baseline_metrics = _nested(baseline, "results", "metrics")
    candidate_metrics = _nested(candidate, "results", "metrics")
    baseline_errors = _nested(baseline, "results", "errors")
    candidate_errors = _nested(candidate, "results", "errors")
    baseline_latencies = _nested(baseline, "results", "latencies")
    candidate_latencies = _nested(candidate, "results", "latencies")
    required_mappings = (
        baseline_metrics,
        candidate_metrics,
        baseline_errors,
        candidate_errors,
        baseline_latencies,
        candidate_latencies,
    )
    if not all(isinstance(value, Mapping) for value in required_mappings):
        report.update(
            status="INCOMPLETE",
            exit_code=STATUS_EXIT_CODES["INCOMPLETE"],
            reason="a required results mapping is missing",
        )
        return report

    incomplete: list[str] = []
    issues: list[dict[str, Any]] = []
    epsilon = float(effective_policy.get("quality_epsilon", 1e-12))
    protected_quality = effective_policy.get("protected_quality")
    metric_patterns: list[str] | None = None
    if isinstance(protected_quality, Mapping) and "metric_patterns" in protected_quality:
        raw_patterns = protected_quality.get("metric_patterns")
        if isinstance(raw_patterns, str):
            raw_patterns = [raw_patterns]
        metric_patterns = [str(pattern) for pattern in (raw_patterns or [])]
    report["quality"]["policy_metric_patterns"] = metric_patterns

    for metric_name, raw_baseline in sorted(baseline_metrics.items()):
        before = _metric_record(raw_baseline)
        if not before or before.get("kind") != "quality" or not before.get("protected", True):
            continue
        if metric_patterns is not None and not any(
            fnmatchcase(metric_name, pattern) for pattern in metric_patterns
        ):
            continue
        after = _metric_record(candidate_metrics.get(metric_name))
        if after is None:
            incomplete.append(f"missing protected metric: {metric_name}")
            continue
        for schema_field in ("kind", "direction", "protected"):
            if before.get(schema_field) != after.get(schema_field):
                incomplete.append(
                    f"metric schema mismatch ({schema_field}): {metric_name}"
                )
                after = None
                break
        if after is None:
            continue
        if before.get("denominator") is not None and before.get("denominator") != after.get("denominator"):
            incomplete.append(f"denominator mismatch: {metric_name}")
            continue
        comparison = {
            "metric": metric_name,
            "baseline": before.get("value"),
            "candidate": after.get("value"),
            "direction": before.get("direction", "higher"),
            "baseline_hit_count": before.get("hit_count"),
            "candidate_hit_count": after.get("hit_count"),
        }
        regression: float
        regressed: bool
        if before.get("hit_count") is not None:
            if after.get("hit_count") is None:
                incomplete.append(f"missing protected hit_count: {metric_name}")
                continue
            direction = before.get("direction", "higher")
            delta = int(after["hit_count"]) - int(before["hit_count"])
            regression = float(-delta if direction == "higher" else delta)
            regressed = regression > 0
        else:
            try:
                baseline_value = float(before["value"])
                candidate_value = float(after["value"])
            except (TypeError, ValueError):
                incomplete.append(f"non-numeric protected metric: {metric_name}")
                continue
            direction = before.get("direction", "higher")
            regression = (
                baseline_value - candidate_value
                if direction == "higher"
                else candidate_value - baseline_value
            )
            regressed = regression > epsilon
        comparison["regression"] = max(0.0, regression)
        comparison["passed"] = not regressed
        report["quality"]["comparisons"].append(comparison)
        if regressed:
            issues.append(
                {
                    "category": "quality",
                    "metric": metric_name,
                    "regression": regression,
                    "waivable": True,
                    "details": comparison,
                }
            )

    for error_name in sorted(set(baseline_errors) | set(candidate_errors)):
        before_raw = baseline_errors.get(error_name, 0)
        if error_name not in candidate_errors:
            incomplete.append(f"missing error counter: {error_name}")
            continue
        try:
            before_count = int(before_raw)
            after_count = int(candidate_errors[error_name])
        except (TypeError, ValueError):
            incomplete.append(f"invalid error counter: {error_name}")
            continue
        comparison = {
            "metric": f"errors.{error_name}",
            "baseline": before_count,
            "candidate": after_count,
            "passed": after_count <= before_count,
        }
        report["errors"]["comparisons"].append(comparison)
        if after_count > before_count:
            issues.append(
                {
                    "category": "errors",
                    "metric": f"errors.{error_name}",
                    "regression": float(after_count - before_count),
                    "waivable": False,
                    "details": comparison,
                }
            )

    latency_policy = effective_policy.get("latency", {})
    environment_compatible = (
        _nested(baseline, "environment", "fingerprint")
        == _nested(candidate, "environment", "fingerprint")
    )
    report["latency"]["environment_compatible"] = environment_compatible
    latency_incomparable = False
    if latency_policy.get("enabled", True):
        if latency_policy.get("require_environment_compatibility", True) and not environment_compatible:
            latency_incomparable = True
            report["latency"]["skipped"].append(
                {"reason": "environment fingerprint differs"}
            )
        else:
            excluded_scopes = set(latency_policy.get("excluded_scopes", ["remote"]))
            percentile_policy = copy.deepcopy(latency_policy.get("percentiles", {}))
            for statistic_name, statistic_policy in latency_policy.get(
                "statistics", {}
            ).items():
                if (
                    isinstance(statistic_policy, Mapping)
                    and statistic_policy.get("gate") is False
                ):
                    percentile_policy.pop(statistic_name, None)
            for stage_name, before_stage in sorted(baseline_latencies.items()):
                if not isinstance(before_stage, Mapping):
                    incomplete.append(f"invalid baseline latency stage: {stage_name}")
                    continue
                if before_stage.get("scope", "local") in excluded_scopes:
                    report["latency"]["skipped"].append(
                        {"stage": stage_name, "reason": "excluded scope"}
                    )
                    continue
                after_stage = candidate_latencies.get(stage_name)
                if not isinstance(after_stage, Mapping):
                    incomplete.append(f"missing latency stage: {stage_name}")
                    continue
                if int(after_stage.get("count", 0)) < int(before_stage.get("count", 0)):
                    incomplete.append(f"fewer latency samples: {stage_name}")
                    continue
                for percentile_name, tolerance in percentile_policy.items():
                    before_value = before_stage.get(percentile_name)
                    after_value = after_stage.get(percentile_name)
                    if before_value is None or after_value is None:
                        incomplete.append(
                            f"missing latency {percentile_name}: {stage_name}"
                        )
                        continue
                    before_seconds, after_seconds = float(before_value), float(after_value)
                    delta = after_seconds - before_seconds
                    relative = (
                        delta / before_seconds
                        if before_seconds > 0
                        else (math.inf if delta > 0 else 0.0)
                    )
                    absolute_limit = float(tolerance.get("absolute_seconds", 0.0))
                    relative_limit = float(tolerance.get("relative", 0.0))
                    regressed = (
                        delta > absolute_limit + epsilon
                        and relative > relative_limit + epsilon
                    )
                    metric_name = f"latency.{stage_name}.{percentile_name}"
                    comparison = {
                        "metric": metric_name,
                        "baseline": before_seconds,
                        "candidate": after_seconds,
                        "delta_seconds": delta,
                        "relative_delta": relative,
                        "absolute_tolerance_seconds": absolute_limit,
                        "relative_tolerance": relative_limit,
                        "passed": not regressed,
                    }
                    report["latency"]["comparisons"].append(comparison)
                    if regressed:
                        issues.append(
                            {
                                "category": "latency",
                                "metric": metric_name,
                                "regression": delta,
                                "waivable": True,
                                "details": comparison,
                            }
                        )

    if incomplete:
        report["incomplete_reasons"] = incomplete
        report["regressions"] = issues
        report.update(
            status="INCOMPLETE",
            exit_code=STATUS_EXIT_CODES["INCOMPLETE"],
            reason="required comparison data is incomplete",
        )
        return report

    unwaived: list[dict[str, Any]] = []
    for issue in issues:
        waiver, rejected = _waiver_for_issue(
            issue, waiver_list, baseline, candidate, effective_policy, now
        )
        report["waivers_rejected"].extend(rejected)
        if waiver is None:
            unwaived.append(issue)
        else:
            issue = {**issue, "waived_by": waiver.get("id")}
            report["waivers_applied"].append(
                {"waiver_id": waiver.get("id"), "metric": issue["metric"]}
            )
        report["regressions"].append(issue)

    if unwaived:
        status = "FAIL"
        reason = "one or more unwaived regressions were detected"
    elif latency_incomparable:
        status = "INCOMPARABLE"
        reason = "quality is comparable, but latency environment differs"
    elif issues:
        status = "PASS_WITH_WAIVERS"
        reason = "all regressions have valid, pinned tradeoff waivers"
    else:
        status = "PASS"
        reason = "no protected metric, error, or latency regression"
    report.update(status=status, exit_code=STATUS_EXIT_CODES[status], reason=reason)
    return report


__all__ = [
    "CUTOFFS",
    "DEFAULT_GATE_POLICY",
    "FINGERPRINT_VERSION",
    "GATE_REPORT_SCHEMA_VERSION",
    "OFFICIAL_CUTOFFS",
    "SNAPSHOT_SCHEMA_VERSION",
    "STATUS_EXIT_CODES",
    "WAIVER_SCHEMA_VERSION",
    "aggregate_recall",
    "aggregate_stage_timings",
    "answer_tokens",
    "answer_scores",
    "best_token_f1",
    "canonical_json",
    "compare_snapshots",
    "concept_coverage",
    "evidence_matches",
    "evidence_rank",
    "exact_answer_correct",
    "fingerprint",
    "first_relevant_rank",
    "flatten_numeric_mapping",
    "flatten_metrics",
    "frame_matches",
    "make_snapshot",
    "normalize_text",
    "normalize_keyframe_id",
    "normalize_video_id",
    "percentile",
    "quality_metric",
    "rank_of_video",
    "recall_flags",
    "score_qa_answer",
    "score_trake_results",
    "score_trake_sequence",
    "snapshot_fingerprint",
    "summarize_latency",
    "summarize_timings",
    "token_f1",
    "video_rank",
    "write_json_atomic",
]
