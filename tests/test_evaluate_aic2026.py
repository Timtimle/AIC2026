from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import evaluate_aic2026 as runner


def test_manifest_loads_all_known_cases_and_required_depths() -> None:
    manifest, cases = runner._load_manifest(runner.DEFAULT_MANIFEST)

    assert tuple(manifest["cutoffs"]) == runner.REQUIRED_CUTOFFS
    assert {suite: len(rows) for suite, rows in cases.items()} == {
        "kis": 8,
        "qa": 2,
        "trake": 6,
    }
    assert manifest["protocol"]["result_depth"] == 100
    assert manifest["protocol"]["kis_result_depth"] == 2000
    assert all(
        len({row["case_id"] for row in rows}) == len(rows)
        for rows in cases.values()
    )


def test_recall_distinguishes_known_hits_truncation_and_execution_errors() -> None:
    # A known rank is a definitive hit even when the returned list is shallower
    # than the requested cutoff.
    assert runner._recall_values(
        [{"rank": 1, "depth": 1, "error": None}],
        rank_key="rank",
        cutoff=100,
        available_depth_key="depth",
    ) == [1]

    # A successful truncated search with no target rank is unknown, not a miss.
    assert runner._recall_values(
        [{"rank": None, "depth": 20, "error": None}],
        rank_key="rank",
        cutoff=50,
        available_depth_key="depth",
    ) == []

    # Execution failures always enter the denominator as misses; shallow or
    # absent output must not turn them into an unavailable metric.
    assert runner._recall_values(
        [
            {"rank": None, "depth": 0, "error": "retrieval failed"},
            {"rank": 3, "depth": 3, "error": None},
        ],
        rank_key="rank",
        cutoff=100,
        available_depth_key="depth",
    ) == [0, 1]


def test_latency_scope_marks_remote_containers_but_keeps_local_stages() -> None:
    policy = runner._load_json(runner.DEFAULT_POLICY)
    latencies = runner._latencies(
        [
            {
                "suite": "qa",
                "timing_seconds": {
                    "wall": 4.0,
                    "qa_total": 3.5,
                    "answer_api": 2.0,
                    "collect_evidence": 1.0,
                },
            },
            {
                "suite": "trake",
                "timing_seconds": {
                    "wall": 5.0,
                    "core_total": 4.5,
                    "decomposition": 1.5,
                    "semantic_retrieval": 2.0,
                },
            },
            {
                "suite": "kis",
                "timing_seconds": {
                    "wall": 1.0,
                    "translation_rewrite": 0.2,
                    "fusion": 0.8,
                },
            },
        ],
        policy,
    )

    for name in (
        "qa.wall",
        "qa.qa_total",
        "qa.answer_api",
        "trake.wall",
        "trake.core_total",
        "trake.decomposition",
        "kis.translation_rewrite",
    ):
        assert latencies[name]["scope"] == "remote"

    for name in (
        "qa.collect_evidence",
        "trake.semantic_retrieval",
        "kis.wall",
        "kis.fusion",
    ):
        assert latencies[name]["scope"] == "local"
        assert latencies[name]["count"] == 1


def test_workload_identity_does_not_depend_on_observed_metric_results() -> None:
    manifest, cases = runner._load_manifest(runner.DEFAULT_MANIFEST)
    metric_names = ("kis.video_recall@1", "qa.answer_exact_accuracy")
    observed = {
        metric_names[0]: {"available": True, "value": 1.0, "denominator": 7},
        metric_names[1]: {"available": True, "value": 0.5, "denominator": 2},
    }
    degraded_or_unavailable = {
        metric_names[0]: {"available": False, "value": None, "denominator": 0},
        metric_names[1]: {"available": True, "value": 0.0, "denominator": 2},
    }

    first = runner._workload(
        manifest,
        cases,
        {"kis", "qa", "trake"},
        observed,
        kis_query_field=None,
    )
    second = runner._workload(
        manifest,
        cases,
        {"kis", "qa", "trake"},
        degraded_or_unavailable,
        kis_query_field=None,
    )

    assert first == second
    assert first["metric_definitions"] == sorted(metric_names)
    assert "available" not in first["metric_definitions"]
    assert runner._sha256_json(first) == runner._sha256_json(second)


def test_partial_trake_annotations_preserve_canonical_event_ordinal() -> None:
    case = {
        "canonical_events": [
            {"event_id": "E1", "description": "prepare ingredients"},
            {
                "event_id": "E2",
                "description": "cook the mixture",
                "evidence_ground_truth": {
                    "frames": [
                        {
                            "video_id": "L26_V406",
                            "keyframe_id": "098",
                            "frame_id": 4164,
                        }
                    ]
                },
            },
            {"event_id": "E3", "description": "serve the result"},
        ]
    }

    canonical, annotated = runner._event_ground_truth(case, ["L26_V406"])

    assert [event["event_id"] for event in canonical] == ["E1", "E2", "E3"]
    assert len(annotated) == 1
    assert annotated[0]["event_id"] == "E2"
    assert annotated[0]["canonical_ordinal"] == 1
    assert annotated[0]["accepted_keyframe_ids"] == ["098"]
    assert annotated[0]["accepted_frame_ids"] == [4164]


def test_run_refuses_to_replace_an_existing_snapshot_before_model_loading(
    tmp_path,
) -> None:
    output = tmp_path / "baseline.json"
    original = b'{"sentinel": true}\n'
    output.write_bytes(original)

    with pytest.raises(FileExistsError, match="snapshot already exists"):
        runner._run_command(
            SimpleNamespace(
                manifest=str(runner.DEFAULT_MANIFEST),
                output=str(output),
                overwrite=False,
            )
        )

    assert output.read_bytes() == original


def test_ocr_audit_reports_missing_inputs_without_scanning(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    audit = runner._ocr_completeness(expected_records=177_321)

    assert audit["complete"] is False
    assert audit["expected_ocr_frame_records"] == 177_321
    assert audit["source_exists"] is False
    assert audit["index_exists"] is False
    assert audit["blocker"] == "OCR source or text index is missing"
