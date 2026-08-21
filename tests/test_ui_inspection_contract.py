from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_kis_double_click_opens_full_image_and_similarity_exists() -> None:
    js = (ROOT / "ui" / "kis.js").read_text(encoding="utf-8")
    html = (ROOT / "ui" / "kis.html").read_text(encoding="utf-8")
    assert "dblclick" in js
    assert "openImageViewer" in js
    assert "/api/kis/similar" in js
    assert "kis-image-modal" in html
    assert "kis-image-stage" in html


def test_trake_double_click_viewer_exists() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "dblclick" in js
    assert "openViewer" in js
    assert "trakeImageModal" in js


def test_qa_evidence_ui_keeps_ai_answer_optional_and_full_image_available() -> None:
    js = (ROOT / "ui" / "qa.js").read_text(encoding="utf-8")
    html = (ROOT / "ui" / "qa.html").read_text(encoding="utf-8")
    assert "/api/qa/evidence" in js
    assert "/api/qa/answer" in js
    assert "ondblclick" in js
    assert "qa-image-modal" in html
    assert "Ask AI" in html


def test_kis_ui_ignores_stale_search_responses() -> None:
    js = (ROOT / "ui" / "kis.js").read_text(encoding="utf-8")
    assert "searchGeneration" in js
    assert "generation !== searchGeneration" in js


def test_qa_ui_matches_official_event_plus_question_structure_and_internal_scroll() -> None:
    js = (ROOT / "ui" / "qa.js").read_text(encoding="utf-8")
    html = (ROOT / "ui" / "qa.html").read_text(encoding="utf-8")
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    assert 'id="qa-event"' in html
    assert 'id="qa-question"' in html
    assert "event_description:eventDescription" in js
    assert "question" in js
    assert ".qa-body{overflow:hidden!important}" in css
    assert ".qa-results-grid" in css and "overflow:auto!important" in css
    assert ".qa-text-evidence" in css and "overflow:auto!important" in css


def test_trake_inspector_surfaces_semantic_alternatives_without_rerun() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    assert "f.alternatives" in js
    assert "selectSemanticAlternative" in js
    assert 'data-semantic-peak="1"' in js
    assert ".trake-alt-strip" in css


def test_trake_semantic_peak_button_owns_click_and_doubleclick() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    # v5 regression contract: nested IMG no longer owns a separate dblclick
    # handler. The exact same BUTTON owns both events, so browser double-click
    # cannot accidentally open the old/current event frame.
    assert "querySelectorAll('[data-semantic-peak=\"1\"]')" in js
    assert "button.addEventListener('click'" in js
    assert "button.addEventListener('dblclick'" in js
    assert "data-open-alt" not in js
    assert "openSemanticAlternative(item,button.dataset.altEvent,button.dataset.altIndex,button.dataset.altKf)" in js


def test_trake_semantic_peak_resolution_requires_stable_index_and_keyframe_match() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "resolveSemanticAlternative" in js
    assert "String(alt?.keyframe_id)!==String(keyframeId)" in js
    assert "return null" in js
    assert "canonicalKeyframeUrl" in js


def test_trake_semantic_peak_single_click_has_obvious_visible_selection() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    assert "aria-pressed" in js
    assert "✓ SELECTED" in js
    assert "data-selected-peak-for" in js
    assert ".trake-alt.active,.trake-alt[aria-pressed=\"true\"]" in css
    assert ".trake-alt-status" in css


def test_trake_semantic_peak_single_click_updates_current_frame_and_submission_without_render() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "syncAlternativeDom" in js
    assert "state.selectedFrames[`${item.video_id}:${eventId}`]=cur" in js
    assert "img.src=cur.image_url||img.src" in js
    assert "el.value=cur.frame_id ?? ''" in js
    assert "code.textContent=submissionCode(item)" in js
    assert "syncDom:true" in js


def test_trake_semantic_peak_doubleclick_builds_viewer_from_exact_alternative() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "function openSemanticAlternative" in js
    assert "selectSemanticAlternative(item,eventId,altIndex,keyframeId,{syncDom:false})" in js
    assert "state.viewer={...cur,video_id:item.video_id,event_id:eventId,image_url:cur.image_url}" in js
    assert "openViewer(base)" not in js


def test_trake_ui_assets_are_cache_busted_and_build_is_visible() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    assert "aic2026-gpt56-explicit-events-v10-20260820" in js
    assert "app.js?v=aic2026-gpt56-explicit-events-v10-20260820" in html
    assert "styles.css?v=aic2026-gpt56-explicit-events-v10-20260820" in html



def test_trake_submission_never_falls_back_to_keyframe_id() -> None:
    js = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
    assert "INVALID: missing original frame_id mapping" in js
    assert ".frame_id || f.keyframe_id" not in js
    assert "value=\"${esc(cur.frame_id??'')}\"" in js
