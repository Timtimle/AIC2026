from __future__ import annotations

import json
from types import SimpleNamespace

from src.tasks.qa import QAPipeline


class FakeTextIndex:
    ready = True
    def has(self, modality: str) -> bool:
        return modality in {"asr", "ocr"}
    def search(self, query, modalities, *, top_k):
        assert modalities == ["asr"]
        return [{"video_id":"L01_V001","keyframe_id":"0002","text_evidence":"spoken answer","text_timestamp_seconds":2.5,"text_start_sec":2.0,"text_end_sec":3.0}]
    def search_ocr(self, query, *, top_k):
        return [{"video_id":"L01_V001","keyframe_id":"0001","text_evidence":"VISIBLE TEXT","text_timestamp_seconds":1.0,"text_start_sec":None,"text_end_sec":None}]


class FakeKIS:
    text_index = FakeTextIndex()
    def search(self, query, *, top_k, search_mode, include_debug_rankings):
        assert include_debug_rankings is False
        return {
            "results": [{"video_id":"L01_V001","keyframe_id":"0001","index":0}],
            "timing_seconds": {"total":0.01},
            "diagnostics": {},
        }


def test_qa_collects_visual_asr_and_ocr_without_api() -> None:
    qa = QAPipeline(FakeKIS())
    evidence = qa.collect_evidence("What is shown?", top_k=5)
    assert len(evidence["results"]) == 1
    assert {row["modality"] for row in evidence["text_evidence"]} == {"asr", "ocr"}
    asr = next(row for row in evidence["text_evidence"] if row["modality"] == "asr")
    assert asr["timestamp_seconds"] == 2.5
    assert asr["start_sec"] == 2.0
    assert asr["end_sec"] == 3.0


def test_qa_json_parser_fails_open_to_raw_answer() -> None:
    parsed = QAPipeline._parse_json("plain answer")
    assert parsed["answer"] == "plain answer"
    assert parsed["confidence"] == 0.0


class FakeSigLIP:
    def __init__(self):
        import numpy as np
        self.metadata = [
            {"video_id": "L26_V406", "keyframe_id": "100", "keyframe_path": "a.jpg"},
            {"video_id": "L26_V406", "keyframe_id": "120", "keyframe_path": "b.jpg"},
            {"video_id": "L26_V406", "keyframe_id": "144", "keyframe_path": "c.jpg"},
            {"video_id": "L26_V406", "keyframe_id": "150", "keyframe_path": "d.jpg"},
        ]
        # Final two frames are the question-answer moment (sandwich assembly).
        self.features = np.asarray(
            [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.1, 0.9]],
            dtype=np.float32,
        )

    def encode_texts(self, texts):
        import numpy as np
        rows = []
        for text in texts:
            lower = str(text).lower()
            if "sandwich" in lower or "after it is fried" in lower:
                rows.append([0.0, 1.0])
            else:
                rows.append([1.0, 0.0])
        return np.asarray(rows, dtype=np.float32)


class CandidateAwareTextIndex:
    ready = True
    def has(self, modality: str) -> bool:
        return modality in {"asr", "ocr"}
    def search(self, query, modalities, *, top_k):
        # Distractor is lexical rank #1 globally; target-video hit rank #2.
        return [
            {"video_id":"L99_V999","keyframe_id":"001","text_evidence":"sandwich unrelated","text_timestamp_seconds":1.0},
            {"video_id":"L26_V406","keyframe_id":"144","text_evidence":"fried salmon sandwich","text_timestamp_seconds":240.0},
        ]
    def search_ocr(self, query, *, top_k):
        return []


class GroundedFakeKIS:
    def __init__(self):
        self.siglip = FakeSigLIP()
        self.text_index = CandidateAwareTextIndex()
        self.mapping = None
        self.pe = None
    def search(self, query, *, top_k, search_mode, include_debug_rankings):
        return {
            "results": [
                {"video_id":"L26_V406","keyframe_id":"100","index":0},
                {"video_id":"L26_V406","keyframe_id":"120","index":1},
            ],
            "timing_seconds": {"total": 0.01},
            "diagnostics": {},
        }


def test_qa_two_stage_localizes_question_inside_event_video() -> None:
    qa = QAPipeline(GroundedFakeKIS())
    evidence = qa.collect_evidence(
        "A chef prepares salmon, coats it and fries it, then assembles a sandwich.",
        "What happens to the salmon after it is fried?",
        top_k=4,
    )
    assert evidence["diagnostics"]["qa_localizer"]["localized"] is True
    assert evidence["results"][0]["video_id"] == "L26_V406"
    assert evidence["results"][0]["keyframe_id"] in {"144", "150"}


def test_qa_text_evidence_prioritizes_candidate_video_over_global_lexical_rank() -> None:
    qa = QAPipeline(GroundedFakeKIS())
    evidence = qa.collect_evidence(
        "A chef prepares salmon and later assembles a sandwich.",
        "What is made after the salmon is fried?",
        top_k=4,
    )
    asr = [row for row in evidence["text_evidence"] if row["modality"] == "asr"]
    assert asr
    assert asr[0]["video_id"] == "L26_V406"


class NameEvidenceSigLIP:
    def __init__(self):
        import numpy as np
        self.metadata = [
            {"video_id": "L30_V012", "keyframe_id": "076"},
            {"video_id": "L30_V012", "keyframe_id": "077"},
            {"video_id": "L30_V012", "keyframe_id": "078"},
            {"video_id": "L30_V012", "keyframe_id": "079"},
        ]
        self.features = np.asarray(
            [[1.0, 0.0], [0.95, 0.05], [0.90, 0.10], [0.85, 0.15]],
            dtype=np.float32,
        )

    def encode_texts(self, texts):
        import numpy as np
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class TemporalNameTextIndex:
    ready = True

    def has(self, modality: str) -> bool:
        return modality in {"asr", "ocr"}

    # Regression setup: lexical search cannot retrieve the answer because the
    # question never contains the name itself.
    def search(self, query, modalities, *, top_k):
        return []

    def search_ocr(self, query, *, top_k):
        return []

    def evidence_for_row_indices(self, row_indices, modalities, *, limit):
        rows = set(int(x) for x in row_indices)
        if 2 not in rows:
            return []
        return [
            {
                "index": 2,
                "video_id": "L30_V012",
                "keyframe_id": "078",
                "text_modality": "ocr",
                "text_evidence": "HUYNH THANH THAO",
                "text_timestamp_seconds": 31.0,
            },
            {
                "index": 2,
                "video_id": "L30_V012",
                "keyframe_id": "078",
                "text_modality": "asr",
                "text_evidence": "Minh ten ho day du la Huynh Thanh Thao",
                "text_timestamp_seconds": 31.1,
                "text_start_sec": 20.0,
                "text_end_sec": 42.0,
            },
        ]


class TemporalNameKIS:
    def __init__(self):
        self.siglip = NameEvidenceSigLIP()
        self.text_index = TemporalNameTextIndex()
        self.mapping = None
        self.pe = None

    def search(self, query, *, top_k, search_mode, include_debug_rankings):
        return {
            "results": [
                {"video_id": "L30_V012", "keyframe_id": "077", "index": 1},
                {"video_id": "L30_V012", "keyframe_id": "076", "index": 0},
            ],
            "timing_seconds": {"total": 0.01},
            "diagnostics": {},
        }


def test_qa_temporal_text_rescues_name_without_question_lexical_overlap() -> None:
    qa = QAPipeline(TemporalNameKIS())
    evidence = qa.collect_evidence(
        "mot nguoi phu nu khuyet tat ngoi xe lan dang sinh song tai HCM",
        "Nguoi phu nu do ten la gi?",
        top_k=4,
        text_top_k=10,
    )
    temporal = [
        row for row in evidence["text_evidence"]
        if row.get("query_source") == "localized_temporal"
    ]
    assert temporal
    assert temporal[0]["video_id"] == "L30_V012"
    assert any("HUYNH THANH THAO" in row["text_evidence"] if "text_evidence" in row else "HUYNH THANH THAO" in row["text"] for row in temporal)
    assert any("HUYNH THANH THAO" in row["text"] for row in temporal)
    asr_source = next(
        source
        for source in temporal[0]["source_frames"]
        if source["modality"] == "asr"
    )
    assert asr_source["keyframe_id"] == "078"
    assert asr_source["start_sec"] == 20.0
    assert asr_source["end_sec"] == 42.0
    assert evidence["diagnostics"]["qa_temporal_text_hits"] >= 1


class CrowdedTemporalSigLIP:
    def __init__(self):
        import numpy as np
        self.metadata = [
            {"video_id": "L30_V012", "keyframe_id": f"{i:03d}"}
            for i in range(1, 117)
        ]
        self.features = np.zeros((116, 2), dtype=np.float32)


class CrowdedTemporalTextIndex:
    ready = True

    def has(self, modality: str) -> bool:
        return modality in {"ocr", "asr"}

    def evidence_for_row_indices(self, row_indices, modalities, *, limit):
        out = []
        for idx in list(row_indices):
            kid = f"{int(idx) + 1:03d}"
            text = f"generic subtitle at {kid}"
            if int(idx) == 77:  # KF078: one step after localized KF077.
                text = "Kinh gui: HUYNH THANH THAO, Xa Trung Lap Thuong, Cu Chi, TPHCM"
            out.append(
                {
                    "index": int(idx),
                    "video_id": "L30_V012",
                    "keyframe_id": kid,
                    "text_modality": "ocr",
                    "text_evidence": text,
                    "text_timestamp_seconds": None,
                }
            )
            if len(out) >= int(limit):
                break
        return out


class CrowdedTemporalKIS:
    def __init__(self):
        self.siglip = CrowdedTemporalSigLIP()
        self.text_index = CrowdedTemporalTextIndex()
        self.mapping = None
        self.pe = None


def test_qa_temporal_context_does_not_truncate_rank6_neighbor() -> None:
    qa = QAPipeline(CrowdedTemporalKIS())
    # Mirrors the real failure shape from the UI: the answer-bearing visual
    # center is only rank 6, and its OCR answer is at the next sampled KF.
    centers = [38, 103, 97, 19, 90, 77, 51, 53, 43, 83, 85, 91]
    localized = [
        {
            "video_id": "L30_V012",
            "keyframe_id": f"{kid:03d}",
            "index": kid - 1,
        }
        for kid in centers
    ]
    rows = qa._collect_temporal_text_evidence(
        localized,
        candidate_videos=[{"video_id": "L30_V012", "video_rank": 1}],
        text_top_k=10,
    )
    assert len(rows) == 10
    rank6 = next(row for row in rows if row["qa_local_visual_rank"] == 6)
    assert rank6["qa_center_keyframe_id"] == "077"
    assert "KF078" in rank6["text"]
    assert "HUYNH THANH THAO" in rank6["text"]
    exact_source = next(row for row in rank6["source_frames"] if row["keyframe_id"] == "078")
    assert exact_source["index"] == 77
    assert exact_source["video_id"] == "L30_V012"
    assert exact_source["modality"] == "ocr"
    augmented, _ = qa._augment_visual_with_text_anchors(localized, rows, top_k=20)
    assert any(row.get("keyframe_id") == "078" for row in augmented[:8])

class WholeVideoContextTextIndex:
    ready = True

    def has(self, modality: str) -> bool:
        return modality in {"ocr", "asr"}

    def evidence_for_row_indices(self, row_indices, modalities, *, limit):
        out = []
        for idx in list(row_indices):
            idx = int(idx)
            kid = f"{idx + 1:03d}"
            # Deliberately put the answer far outside every +/-4 localized
            # window.  Generic repeated text simulates subtitles/watermarks.
            text = f"tuoitreTV generic interview subtitle {kid}"
            if idx == 8:  # KF009
                text = "tuoitreTV HUYNH THANH THAO Xa Trung Lap Thuong, Huyen Cu Chi, TP.HCM"
            out.append(
                {
                    "index": idx,
                    "video_id": "L30_V012",
                    "keyframe_id": kid,
                    "text_modality": "ocr",
                    "text_evidence": text,
                    "text_timestamp_seconds": None,
                }
            )
            if len(out) >= int(limit):
                break
        return out


class WholeVideoContextKIS:
    def __init__(self):
        self.siglip = CrowdedTemporalSigLIP()
        self.text_index = WholeVideoContextTextIndex()
        self.mapping = None
        self.pe = None


def test_qa_candidate_video_context_rescues_far_lower_third_generically() -> None:
    qa = QAPipeline(WholeVideoContextKIS())
    centers = [38, 103, 97, 19, 90, 77, 51, 53, 43, 83, 85, 91]
    localized = [
        {
            "video_id": "L30_V012",
            "keyframe_id": f"{kid:03d}",
            "index": kid - 1,
        }
        for kid in centers
    ]
    rows = qa._collect_candidate_video_context(
        "mot nguoi phu nu khuyet tat ngoi xe lan dang sinh song tai HCM",
        "Nguoi phu nu do ten la gi?",
        localized,
        candidate_videos=[{"video_id": "L30_V012", "video_rank": 1}],
        text_top_k=10,
    )
    assert rows
    assert all(row["query_source"] == "candidate_video_context" for row in rows)
    assert any(row["keyframe_id"] == "009" for row in rows)
    assert any("HUYNH THANH THAO" in row["text"] for row in rows)


def test_qa_candidate_video_context_promotes_exact_text_frame_into_vlm_images() -> None:
    qa = QAPipeline(WholeVideoContextKIS())
    centers = [38, 103, 97, 19, 90, 77, 51, 53, 43, 83, 85, 91]
    localized = [
        {"video_id": "L30_V012", "keyframe_id": f"{kid:03d}", "index": kid - 1}
        for kid in centers
    ]
    context = qa._collect_candidate_video_context(
        "mot nguoi phu nu khuyet tat ngoi xe lan dang sinh song tai HCM",
        "Nguoi phu nu do ten la gi?",
        localized,
        candidate_videos=[{"video_id": "L30_V012", "video_rank": 1}],
        text_top_k=10,
    )
    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized, context, top_k=20
    )
    assert anchor_count >= 1
    anchor = next(row for row in augmented if row.get("qa_text_anchor"))
    assert anchor["keyframe_id"] == "009"
    # Default Q&A sends 8 images; the exact text-bearing frame must be among them.
    assert any(row.get("keyframe_id") == "009" for row in augmented[:8])


def test_qa_temporal_provenance_does_not_starve_whole_video_context_anchor() -> None:
    qa = QAPipeline(WholeVideoContextKIS())
    centers = [38, 103, 97, 19, 90, 77, 51, 53, 43, 83, 85, 91]
    localized = [
        {"video_id": "L30_V012", "keyframe_id": f"{kid:03d}", "index": kid - 1}
        for kid in centers
    ]
    evidence = qa._collect_text_evidence(
        "an interview in a candidate video",
        "What identifying text is shown?",
        candidate_videos=[{"video_id": "L30_V012", "video_rank": 1}],
        localized_rows=localized,
        text_top_k=10,
    )
    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized,
        evidence,
        top_k=20,
    )

    assert anchor_count == 3
    assert any(row.get("qa_text_anchor_source") == "localized_temporal" for row in augmented[:8])
    context_anchor = next(
        row for row in augmented[:8]
        if row.get("qa_text_anchor_source") == "candidate_video_context"
    )
    assert context_anchor["keyframe_id"] == "009"


def test_qa_temporal_anchor_budget_balances_information_and_parent_rank() -> None:
    metadata = [
        {"video_id": "L01_V001", "keyframe_id": f"{index:03d}"}
        for index in range(10)
    ]
    qa = QAPipeline(SimpleNamespace(siglip=SimpleNamespace(metadata=metadata), mapping=None))
    localized = [{**metadata[index], "index": index} for index in range(5)]

    def temporal(rank: int, index: int, token_count: int) -> dict:
        text = " ".join(f"token{part}" for part in range(token_count))
        return {
            "query_source": "localized_temporal",
            "rank": rank,
            "source_frames": [
                {
                    "index": index,
                    "video_id": "L01_V001",
                    "keyframe_id": f"{index:03d}",
                    "modality": "ocr",
                    "text_excerpt": text,
                    "temporal_distance": 1,
                }
            ],
        }

    evidence = [
        temporal(1, 5, 14),
        temporal(2, 6, 16),
        temporal(3, 7, 20),
        temporal(9, 8, 24),
        {
            "query_source": "candidate_video_context",
            "rank": 1,
            "index": 9,
            "video_id": "L01_V001",
            "keyframe_id": "009",
            "text": "whole video context",
        },
    ]

    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized,
        evidence,
        top_k=20,
    )

    assert anchor_count == 3
    assert [row["keyframe_id"] for row in augmented[5:8]] == ["005", "007", "009"]


def test_qa_unselected_temporal_candidate_does_not_suppress_context_anchor() -> None:
    metadata = [
        {"video_id": "L01_V001", "keyframe_id": f"{index:03d}"}
        for index in range(10)
    ]
    qa = QAPipeline(SimpleNamespace(siglip=SimpleNamespace(metadata=metadata), mapping=None))
    localized = [{**metadata[index], "index": index} for index in range(5)]

    def source(query_source: str, rank: int, index: int, text: str) -> dict:
        if query_source == "candidate_video_context":
            return {
                "query_source": query_source,
                "rank": rank,
                "index": index,
                "video_id": "L01_V001",
                "keyframe_id": f"{index:03d}",
                "text": text,
            }
        return {
            "query_source": query_source,
            "rank": rank,
            "source_frames": [
                {
                    "index": index,
                    "video_id": "L01_V001",
                    "keyframe_id": f"{index:03d}",
                    "modality": "ocr",
                    "text_excerpt": text,
                    "temporal_distance": 1,
                }
            ],
        }

    evidence = [
        source("localized_temporal", 1, 5, "first temporal evidence"),
        source("localized_temporal", 2, 6, "strong specific temporal evidence with details"),
        source("localized_temporal", 3, 9, "weak text"),
        source("candidate_video_context", 1, 9, "highest ranked whole video context"),
        source("candidate_video_context", 2, 7, "second whole video context"),
    ]

    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized,
        evidence,
        top_k=20,
    )

    assert anchor_count == 3
    assert [row["keyframe_id"] for row in augmented[5:8]] == ["005", "006", "009"]


class SourceProvenanceSigLIP:
    def __init__(self):
        self.metadata = [
            {"video_id": "L01_V001", "keyframe_id": kid}
            for kid in ("009", "010", "020", "030", "040", "050", "060", "070", "080")
        ]


class SourceProvenanceTextIndex:
    ready = True

    def has(self, modality: str) -> bool:
        return modality in {"ocr", "asr"}

    def evidence_for_row_indices(self, row_indices, modalities, *, limit):
        requested = {int(value) for value in row_indices}
        rows = []
        if 1 in requested:
            rows.append(
                {
                    "index": 1,
                    "video_id": "L01_V001",
                    "keyframe_id": "010",
                    "text_modality": "ocr",
                    "text_evidence": "nearby scene text",
                    "text_timestamp_seconds": 10.0,
                }
            )
        if 0 in requested:
            rows.append(
                {
                    "index": 0,
                    "video_id": "L01_V001",
                    "keyframe_id": "009",
                    "text_modality": "ocr",
                    "text_evidence": "VISIBLE SUPPORT",
                    "text_timestamp_seconds": 9.0,
                }
            )
        return rows[: int(limit)]


class SourceProvenanceKIS:
    def __init__(self):
        self.siglip = SourceProvenanceSigLIP()
        self.text_index = SourceProvenanceTextIndex()
        self.mapping = None


def test_qa_promotes_exact_temporal_text_source_after_visual_leaders() -> None:
    qa = QAPipeline(SourceProvenanceKIS())
    localized = [
        {
            **qa.kis.siglip.metadata[index],
            "index": index,
            "score": 1.0 - rank / 10.0,
            "qa_local_score": 1.0 - rank / 10.0,
        }
        for rank, index in enumerate((1, 2, 3, 4, 5, 6, 7, 8, 0), start=1)
    ]
    temporal = qa._collect_temporal_text_evidence(
        localized,
        candidate_videos=[{"video_id": "L01_V001", "video_rank": 1}],
        text_top_k=4,
    )

    assert temporal[0]["keyframe_id"] == "010"
    assert [(row["index"], row["keyframe_id"]) for row in temporal[0]["source_frames"]] == [
        (1, "010"),
        (0, "009"),
    ]

    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized,
        temporal,
        top_k=20,
    )

    assert anchor_count == 1
    assert [row["keyframe_id"] for row in augmented[:5]] == [
        "010", "020", "030", "040", "050",
    ]
    anchor = augmented[5]
    assert anchor["keyframe_id"] == "009"
    assert anchor["index"] == 0
    assert anchor["score"] == localized[-1]["score"]
    assert anchor["qa_local_score"] == localized[-1]["qa_local_score"]
    assert anchor["qa_text_anchor_source"] == "localized_temporal"
    assert len(augmented) == len(localized)
    assert "qa_text_anchor" not in localized[-1]


def test_qa_rejects_mismatched_source_frame_identity() -> None:
    qa = QAPipeline(SourceProvenanceKIS())
    localized = [
        {**qa.kis.siglip.metadata[index], "index": index}
        for index in (1, 2, 3, 4, 5)
    ]
    corrupt = [
        {
            "query_source": "localized_temporal",
            "rank": 1,
            "source_frames": [
                {
                    "index": 0,
                    "video_id": "L99_V999",
                    "keyframe_id": "009",
                    "modality": "ocr",
                    "text_excerpt": "mismatched source",
                }
            ],
        }
    ]

    augmented, anchor_count = qa._augment_visual_with_text_anchors(
        localized,
        corrupt,
        top_k=20,
    )

    assert anchor_count == 0
    assert augmented == localized


def test_qa_answer_links_text_source_to_exact_exposed_image(tmp_path) -> None:
    qa = QAPipeline(SourceProvenanceKIS())
    center_path = tmp_path / "010.jpg"
    source_path = tmp_path / "009.jpg"
    center_path.write_bytes(b"center")
    source_path.write_bytes(b"source")
    paths = {
        ("L01_V001", "010"): center_path,
        ("L01_V001", "009"): source_path,
    }

    class CapturingResponses:
        def __init__(self):
            self.prompt = ""

        def create(self, *, model, input, **kwargs):
            self.prompt = input[0]["content"][0]["text"]
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "answer": "visible support",
                        "confidence": 1.0,
                        "best_image_id": "I02",
                        "evidence": ["T01", "I02"],
                        "justification": "The exact source image contains the text.",
                    }
                )
            )

    responses = CapturingResponses()
    qa._client = SimpleNamespace(responses=responses)
    text_evidence = [
        {
            "modality": "ocr",
            "video_id": "L01_V001",
            "keyframe_id": "010",
            "text": "[OCR KF010] nearby scene text | [OCR KF009] VISIBLE SUPPORT",
            "source_frames": [
                {
                    "index": 1,
                    "video_id": "L01_V001",
                    "keyframe_id": "010",
                    "modality": "ocr",
                    "text": "nearby scene text",
                },
                {
                    "index": 0,
                    "video_id": "L01_V001",
                    "keyframe_id": "009",
                    "modality": "ocr",
                    "text": "VISIBLE SUPPORT",
                },
                {
                    "index": 0,
                    "video_id": "L01_V001",
                    "keyframe_id": "009",
                    "modality": "asr",
                    "text": "spoken support",
                    "start_sec": 8.0,
                    "end_sec": 10.0,
                },
                {
                    "index": 0,
                    "video_id": "L01_V001",
                    "keyframe_id": "010",
                    "modality": "corrupt",
                    "text": "must not be linked",
                },
            ],
        }
    ]

    answer = qa.answer(
        "An event occurs.",
        "What visible text answers the question?",
        candidates=[
            {"video_id": "L01_V001", "keyframe_id": "010", "frame_id": 10},
            {"video_id": "L01_V001", "keyframe_id": "009", "frame_id": 9},
        ],
        text_evidence=text_evidence,
        image_resolver=lambda vid, kid: paths.get((vid, kid)),
    )

    assert "OCR L01_V001/009=I02" in responses.prompt
    assert "ASR L01_V001/009 span=8.00-10.00s=I02" in responses.prompt
    assert "CORRUPT L01_V001/010" not in responses.prompt
    assert answer["best_image_id"] == "I02"
    assert answer["submission"]["keyframe_id"] == "009"
    assert answer["submission"]["frame_id"] == 9


def test_qa_candidate_video_rerank_uses_question_local_evidence_without_new_candidates() -> None:
    import numpy as np

    candidates = [
        {"video_id": "A", "rrf": 0.0710, "video_rank": 1},
        {"video_id": "B", "rrf": 0.0709, "video_rank": 2},
        {"video_id": "C", "rrf": 0.0500, "video_rank": 3},
    ]
    # A and B are almost tied by event retrieval, but B has consistently much
    # stronger question-local evidence. C must never be introduced/expanded.
    scores = np.asarray([0.55, 0.56, 0.54, 0.91, 0.90, 0.89, 0.30, 0.31, 0.29], dtype=np.float32)
    reranked, diag = QAPipeline._rerank_videos_with_local_evidence(
        candidates,
        video_slices={"A": (0, 3), "B": (3, 6), "C": (6, 9)},
        local_scores=scores,
        alpha=0.40,
        top_frames=3,
    )
    assert diag["enabled"] is True
    assert [r["video_id"] for r in reranked] == ["B", "A", "C"]
    assert {r["video_id"] for r in reranked} == {"A", "B", "C"}
    assert reranked[0]["qa_original_video_rank"] == 2


def test_qa_candidate_video_rerank_keeps_strong_event_lead_when_local_signal_is_weak() -> None:
    import numpy as np

    candidates = [
        {"video_id": "A", "rrf": 0.090, "video_rank": 1},
        {"video_id": "B", "rrf": 0.040, "video_rank": 2},
    ]
    scores = np.asarray([0.70, 0.68, 0.69, 0.78, 0.77, 0.79], dtype=np.float32)
    reranked, _ = QAPipeline._rerank_videos_with_local_evidence(
        candidates,
        video_slices={"A": (0, 3), "B": (3, 6)},
        local_scores=scores,
        alpha=0.40,
        top_frames=3,
    )
    assert [r["video_id"] for r in reranked] == ["A", "B"]
