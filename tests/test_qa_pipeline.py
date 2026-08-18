from __future__ import annotations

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
