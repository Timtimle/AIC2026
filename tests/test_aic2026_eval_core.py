from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from scripts.aic2026_eval_core import (
    OFFICIAL_CUTOFFS,
    WAIVER_SCHEMA_VERSION,
    aggregate_recall,
    aggregate_stage_timings,
    compare_snapshots,
    evidence_matches,
    fingerprint,
    make_snapshot,
    normalize_text,
    percentile,
    quality_metric,
    score_qa_answer,
    score_trake_results,
    score_trake_sequence,
    snapshot_fingerprint,
    token_f1,
    video_rank,
    write_json_atomic,
)


def test_canonical_fingerprint_is_order_independent_and_versioned() -> None:
    assert fingerprint({"b": 2, "a": [1]}) == fingerprint({"a": [1], "b": 2})
    assert fingerprint({"a": 1}).startswith("canonical-json-v1:sha256:")


def test_text_normalization_and_qa_scoring_are_accent_insensitive() -> None:
    assert normalize_text("  Huỳnh-Thanh_Thảo! ") == "huynh thanh thao"
    scored = score_qa_answer(
        "A salmon sandwich.",
        ["sandwich", "a salmon sandwich"],
        concepts=[{"id": "food", "phrases": ["sandwich", "burger"]}],
    )
    assert scored["exact_correct"] is True
    assert scored["semantic_correct"] is True
    assert scored["concepts"]["matched_count"] == 1
    assert token_f1("salmon sandwich", "a salmon sandwich") == pytest.approx(0.8)


def test_percentile_is_linear_and_stage_aggregation_preserves_scope() -> None:
    assert percentile([1, 2, 3, 4], 0.50) == 2.5
    assert percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    stages = aggregate_stage_timings(
        [{"retrieve": 1.0, "nested": {"rerank": 2.0}}, {"retrieve": 3.0}],
        scope="local",
    )
    assert stages["retrieve"]["p50"] == 2.0
    assert stages["retrieve"]["count"] == 2
    assert stages["nested.rerank"]["count"] == 1
    assert stages["nested.rerank"]["scope"] == "local"


def test_video_ranks_and_official_recall_count_failures_as_misses() -> None:
    rows = [
        {"video_id": "l01_v001.mp4"},
        {"video_id": "L01_V001"},
        {"video_id": "L02_V002"},
    ]
    assert video_rank(rows, "L02_V002") == 3
    assert video_rank(rows, "L02_V002.mp4", unique_videos=True) == 2
    recall = aggregate_recall([1, 6, None])
    assert tuple(int(name.split("@")[1]) for name in recall) == OFFICIAL_CUTOFFS
    assert recall["recall@1"]["hit_count"] == 1
    assert recall["recall@5"]["denominator"] == 3
    assert recall["recall@20"]["hit_count"] == 2


def test_evidence_matching_never_confuses_keyframe_and_original_frame() -> None:
    gt = {
        "gt_video_id": "L30_V012",
        "accepted_keyframe_ids": ["009"],
        "accepted_frame_ids": [852],
        "accepted_frame_ranges": [[1100, 1120]],
    }
    assert evidence_matches(
        {"video_id": "L30_V012", "keyframe_id": 9, "frame_id": 1}, gt
    )
    assert evidence_matches(
        {"video_id": "L30_V012", "keyframe_id": "999", "frame_id": "852"}, gt
    )
    assert evidence_matches(
        {"video_id": "L30_V012", "keyframe_id": "999", "frame_id": 1119}, gt
    )
    assert not evidence_matches(
        {"video_id": "L30_V012", "keyframe_id": "852"},
        {"gt_video_id": "L30_V012", "accepted_frame_ids": [852]},
    )
    assert not evidence_matches(
        {"video_id": "L99_V999", "keyframe_id": "009"}, gt
    )


def test_trake_event_frame_scoring_supports_ids_order_and_cutoffs() -> None:
    events = [
        {"event_id": "prepare", "accepted_keyframe_ids": [10]},
        {"event_id": "serve", "accepted_frame_ranges": [[100, 110]]},
    ]
    sequence = [
        {"event_id": "prepare", "keyframe_id": "010"},
        {"event_id": "serve", "frame_id": 105},
    ]
    scored = score_trake_sequence(sequence, events, video_id="L26_V406")
    assert scored["event_hit_count"] == 2
    assert scored["all_events_correct"] is True
    assert scored["event_order_correct"] is True

    results = [
        {"video_id": "L00_V000", "sequence": []},
        {"video_id": "L26_V406", "sequence": sequence},
    ]
    all_scores = score_trake_results(results, "L26_V406", events)
    assert all_scores["video_rank"] == 2
    assert all_scores["by_cutoff"]["recall@1"] == 0
    assert all_scores["by_cutoff"]["event_frame_recall@5"] == 1.0
    assert all_scores["by_cutoff"]["sequence_frame_recall@5"] == 1


def test_trake_manifest_shape_scores_only_explicit_nested_event_evidence() -> None:
    canonical_events = [
        {"event_id": "E1", "evidence_ground_truth": None},
        {
            "event_id": "E2",
            "evidence_ground_truth": {
                "match_policy": "any",
                "frames": [
                    {
                        "video_id": "L26_V406",
                        "keyframe_id": "098",
                        "frame_id": 4164,
                        "timestamp_seconds": 166.56,
                    }
                ],
            },
        },
    ]
    sequence = [
        {"event_id": "E1", "keyframe_id": "001"},
        {"event_id": "E2", "keyframe_id": 98, "frame_id": 4164},
    ]
    score = score_trake_sequence(sequence, canonical_events, video_id="L26_V406")
    assert score["canonical_event_count"] == 2
    assert score["annotated_event_count"] == 1
    assert score["unannotated_event_count"] == 1
    assert score["event_hit_count"] == 1
    assert score["event_frame_accuracy"] == 1.0

    video_only = score_trake_sequence(
        sequence, [{"event_id": "E1", "evidence_ground_truth": None}]
    )
    assert video_only["annotated_event_count"] == 0
    assert video_only["event_frame_accuracy"] is None
    assert video_only["all_events_correct"] is None


def test_trake_sequence_recall_requires_correct_event_order() -> None:
    events = [
        {"event_id": "E1", "accepted_keyframe_ids": [10]},
        {"event_id": "E2", "accepted_keyframe_ids": [20]},
    ]
    reversed_sequence = [
        {"event_id": "E2", "keyframe_id": 20},
        {"event_id": "E1", "keyframe_id": 10},
    ]
    sequence_score = score_trake_sequence(
        reversed_sequence, events, video_id="L26_V406"
    )
    assert sequence_score["event_frame_accuracy"] == 1.0
    assert sequence_score["all_events_correct"] is True
    assert sequence_score["event_order_correct"] is False

    result_score = score_trake_results(
        [{"video_id": "L26_V406", "sequence": reversed_sequence}],
        "L26_V406",
        events,
    )
    assert result_score["by_cutoff"]["event_frame_recall@1"] == 1.0
    assert result_score["by_cutoff"]["sequence_frame_recall@1"] == 0


def test_trake_partial_annotation_uses_canonical_ordinal_not_row_index() -> None:
    # Only canonical E2 is annotated.  Its generated event_id does not match,
    # so positional fallback must retain E2's original zero-based slot (1).
    annotated_only = [
        {
            "event_id": "E2",
            "canonical_ordinal": 1,
            "event_index": 999,
            "accepted_keyframe_ids": [20],
        }
    ]
    sequence = [
        # ``index`` is a global frame/index value, not an event position.  It
        # deliberately equals the GT event_index and must not hijack matching.
        {"event_id": "generated-a", "index": 999, "keyframe_id": 10},
        {"event_id": "generated-b", "index": 123, "keyframe_id": 20},
    ]
    score = score_trake_sequence(sequence, annotated_only, video_id="L26_V406")
    assert score["annotated_event_count"] == 1
    assert score["event_hit_count"] == 1
    assert score["details"][0]["sequence_position"] == 1


def _snapshot(
    *,
    hits: int = 2,
    benefit: float = 0.5,
    errors: int = 0,
    latency: float = 1.0,
    workload_query: str = "same",
    environment_name: str = "machine-a",
    index_name: str = "abc",
    dataset_name: str = "dataset-a",
):
    return make_snapshot(
        suite_id="unit",
        workload={"query": workload_query},
        protocol={"cutoffs": list(OFFICIAL_CUTOFFS), "repeats": 3},
        indexes={"siglip": index_name},
        models={"siglip": "def"},
        environment={"machine": environment_name},
        metrics={
            "kis.recall@1": quality_metric(hits / 4, hit_count=hits, denominator=4),
            "qa.token_f1": quality_metric(benefit),
        },
        latencies={
            "kis.total": {
                "count": 3,
                "mean": latency,
                "p50": latency,
                "p95": latency,
                "max": latency,
                "scope": "local",
            },
            "qa.remote": {
                "count": 3,
                "mean": 99.0,
                "p50": 99.0,
                "p95": 99.0,
                "max": 99.0,
                "scope": "remote",
            },
        },
        errors={"total": errors},
        dataset={"keyframe_metadata": dataset_name},
        created_at_utc="2026-08-18T00:00:00+00:00",
    )


def _refresh_snapshot(snapshot):
    snapshot["snapshot_fingerprint"] = snapshot_fingerprint(snapshot)
    return snapshot


def test_equal_snapshots_pass_and_remote_latency_is_excluded() -> None:
    baseline = _snapshot()
    candidate = _snapshot()
    report = compare_snapshots(baseline, candidate)
    assert report["status"] == "PASS"
    assert report["exit_code"] == 0
    assert report["latency"]["skipped"] == [
        {"stage": "qa.remote", "reason": "excluded scope"}
    ]


def test_any_protected_hit_count_loss_fails_even_if_other_metric_improves() -> None:
    baseline = _snapshot(hits=2, benefit=0.5)
    candidate = _snapshot(hits=1, benefit=0.9)
    report = compare_snapshots(baseline, candidate)
    assert report["status"] == "FAIL"
    assert report["exit_code"] == 1
    assert [row["metric"] for row in report["regressions"]] == ["kis.recall@1"]


def test_missing_metric_and_increased_errors_cannot_silently_pass() -> None:
    baseline = _snapshot()
    candidate = _snapshot(errors=1)
    del candidate["results"]["metrics"]["kis.recall@1"]
    _refresh_snapshot(candidate)
    report = compare_snapshots(baseline, candidate)
    assert report["status"] == "INCOMPLETE"
    assert report["exit_code"] == 2
    assert "missing protected metric: kis.recall@1" in report["incomplete_reasons"]


def test_workload_mismatch_is_incomparable_before_quality_comparison() -> None:
    report = compare_snapshots(_snapshot(), _snapshot(workload_query="different"))
    assert report["status"] == "INCOMPARABLE"
    assert report["exit_code"] == 3
    assert next(row for row in report["compatibility"] if row["field"] == "workload")[
        "compatible"
    ] is False


def test_system_under_test_can_change_but_dataset_identity_cannot() -> None:
    optimized = compare_snapshots(_snapshot(index_name="old"), _snapshot(index_name="new"))
    assert optimized["status"] == "PASS"
    assert optimized["system_deltas"]["indexes_changed"] is True

    wrong_dataset = compare_snapshots(
        _snapshot(dataset_name="dataset-a"), _snapshot(dataset_name="dataset-b")
    )
    assert wrong_dataset["status"] == "INCOMPARABLE"
    dataset_check = next(
        row for row in wrong_dataset["compatibility"] if row["field"] == "dataset"
    )
    assert dataset_check["compatible"] is False


def test_new_nonzero_error_counter_is_a_regression() -> None:
    baseline = _snapshot()
    candidate = _snapshot()
    candidate["results"]["errors"]["new_stage"] = 1
    _refresh_snapshot(candidate)
    report = compare_snapshots(baseline, candidate)
    assert report["status"] == "FAIL"
    assert any(row["metric"] == "errors.new_stage" for row in report["regressions"])


def test_latency_regression_requires_both_absolute_and_relative_thresholds() -> None:
    baseline = _snapshot(latency=1.0)
    # Relative delta is 20%, but 0.2 seconds is below the p95/max absolute gates.
    small = compare_snapshots(baseline, _snapshot(latency=1.2))
    assert small["status"] == "FAIL"  # p50: >10% and >0.10 seconds.
    failed = {row["metric"] for row in small["regressions"]}
    assert failed == {"latency.kis.total.p50"}

    # Delta is not strictly greater than either absolute threshold: all pass.
    within = compare_snapshots(baseline, _snapshot(latency=1.1))
    assert within["status"] == "PASS"


def test_latency_max_is_recorded_but_never_default_hard_gate() -> None:
    baseline = _snapshot(latency=1.0)
    candidate = _snapshot(latency=1.0)
    candidate["results"]["latencies"]["kis.total"]["max"] = 100.0
    _refresh_snapshot(candidate)
    report = compare_snapshots(baseline, candidate)
    assert report["status"] == "PASS"
    assert all(
        row["metric"] != "latency.kis.total.max"
        for row in report["latency"]["comparisons"]
    )

    explicit_but_disabled = compare_snapshots(
        baseline,
        candidate,
        policy={
            "latency": {
                "percentiles": {
                    "max": {"relative": 0.01, "absolute_seconds": 0.01}
                },
                "statistics": {"max": {"gate": False, "report": True}},
            }
        },
    )
    assert explicit_but_disabled["status"] == "PASS"


def test_environment_mismatch_keeps_quality_valid_but_latency_incomparable() -> None:
    report = compare_snapshots(
        _snapshot(environment_name="a"), _snapshot(environment_name="b")
    )
    assert report["status"] == "INCOMPARABLE"
    assert report["reason"] == "quality is comparable, but latency environment differs"


def test_snapshot_fingerprint_is_required_and_must_match_exact_content() -> None:
    baseline = _snapshot()
    missing = _snapshot()
    missing.pop("snapshot_fingerprint")
    missing_report = compare_snapshots(baseline, missing)
    assert missing_report["status"] == "INCOMPLETE"
    assert missing_report["exit_code"] == 2
    assert missing_report["snapshot_integrity"][1]["valid"] is False

    stale = _snapshot()
    stale["metadata"]["post_snapshot_mutation"] = True
    stale_report = compare_snapshots(baseline, stale)
    assert stale_report["status"] == "INCOMPLETE"
    assert stale_report["snapshot_integrity"][1]["stored"] != stale_report[
        "snapshot_integrity"
    ][1]["recomputed"]


def test_policy_metric_patterns_define_protected_quality_subset() -> None:
    baseline = _snapshot(hits=2, benefit=0.5)
    both_worse = _snapshot(hits=1, benefit=0.1)
    policy = {"protected_quality": {"metric_patterns": ["kis.recall@*"]}}
    failed = compare_snapshots(baseline, both_worse, policy=policy)
    assert failed["status"] == "FAIL"
    assert [row["metric"] for row in failed["quality"]["comparisons"]] == [
        "kis.recall@1"
    ]
    assert [row["metric"] for row in failed["regressions"]] == ["kis.recall@1"]

    diagnostic_only_loss = _snapshot(hits=2, benefit=0.1)
    passed = compare_snapshots(baseline, diagnostic_only_loss, policy=policy)
    assert passed["status"] == "PASS"
    assert [row["metric"] for row in passed["quality"]["comparisons"]] == [
        "kis.recall@1"
    ]


def test_waiver_requires_exact_snapshot_pins_expiry_limit_and_benefit() -> None:
    baseline = _snapshot(hits=2, benefit=0.5)
    candidate = _snapshot(hits=1, benefit=0.8)
    waiver = {
        "schema_version": WAIVER_SCHEMA_VERSION,
        "waivers": [
            {
                "id": "tradeoff-001",
                "owner": "evaluation-team",
                "metric": "kis.recall@1",
                "baseline_snapshot_fingerprint": snapshot_fingerprint(baseline),
                "candidate_snapshot_fingerprint": snapshot_fingerprint(candidate),
                "reason": "A documented precision tradeoff approved for this exact run.",
                "expires_at_utc": "2026-09-01T00:00:00Z",
                "maximum_regression": 1,
                "required_benefit": {
                    "metric": "qa.token_f1",
                    "minimum_improvement": 0.2,
                },
            }
        ],
    }
    report = compare_snapshots(
        baseline,
        candidate,
        waivers=waiver,
        now=datetime(2026, 8, 18, tzinfo=timezone.utc),
    )
    assert report["status"] == "PASS_WITH_WAIVERS"
    assert report["waivers_applied"] == [
        {"waiver_id": "tradeoff-001", "metric": "kis.recall@1"}
    ]

    waiver["waivers"][0]["candidate_snapshot_fingerprint"] = "wrong"
    rejected = compare_snapshots(
        baseline,
        candidate,
        waivers=waiver,
        now=datetime(2026, 8, 18, tzinfo=timezone.utc),
    )
    assert rejected["status"] == "FAIL"
    assert "candidate snapshot fingerprint does not match" in rejected[
        "waivers_rejected"
    ][0]["reasons"]


def test_valid_quality_waiver_does_not_make_latency_environment_comparable() -> None:
    baseline = _snapshot(hits=2, benefit=0.5, environment_name="machine-a")
    candidate = _snapshot(hits=1, benefit=0.8, environment_name="machine-b")
    waivers = {
        "schema_version": WAIVER_SCHEMA_VERSION,
        "waivers": [
            {
                "id": "tradeoff-cross-machine",
                "owner": "evaluation-team",
                "metric": "kis.recall@1",
                "baseline_snapshot_fingerprint": snapshot_fingerprint(baseline),
                "candidate_snapshot_fingerprint": snapshot_fingerprint(candidate),
                "reason": "Approved quality tradeoff, independent of latency comparability.",
                "expires_at_utc": "2026-09-01T00:00:00Z",
                "maximum_regression": 1,
                "required_benefit": {
                    "metric": "qa.token_f1",
                    "minimum_improvement": 0.2,
                },
            }
        ],
    }
    report = compare_snapshots(
        baseline,
        candidate,
        waivers=waivers,
        now=datetime(2026, 8, 18, tzinfo=timezone.utc),
    )
    assert report["waivers_applied"] == [
        {"waiver_id": "tradeoff-cross-machine", "metric": "kis.recall@1"}
    ]
    assert report["status"] == "INCOMPARABLE"
    assert report["exit_code"] == 3
    assert report["latency"]["environment_compatible"] is False


def test_atomic_json_writer_emits_stable_readable_json(tmp_path) -> None:
    destination = tmp_path / "nested" / "snapshot.json"
    returned = write_json_atomic(destination, {"z": 1, "name": "Thảo"})
    assert returned == destination
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "name": "Thảo",
        "z": 1,
    }
    assert not list(destination.parent.glob("*.tmp"))
