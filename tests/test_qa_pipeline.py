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
