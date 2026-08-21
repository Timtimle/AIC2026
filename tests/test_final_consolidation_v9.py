from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_kis_visible_slogan_removed_and_cache_busted():
    html = (ROOT / 'ui' / 'kis.html').read_text(encoding='utf-8')
    assert 'operator-first retrieval' not in html
    assert 'frame-safe submission' not in html
    assert 'official-submission-v8-20260820' in html


def test_kis_image_first_full_frame_contract():
    css = (ROOT / 'ui' / 'styles.css').read_text(encoding='utf-8')
    js = (ROOT / 'ui' / 'kis.js').read_text(encoding='utf-8')
    assert 'object-fit:contain!important' in css.replace(' ', '')
    assert 'kis-image-first' in js
    assert 'openImageViewer(r)' in js
    # Grid cards deliberately omit verbose evidence/footer chrome.
    start = js.index('function resultCard')
    end = js.index('function render()', start)
    card = js[start:end]
    assert 'kis-evidence-row' not in card
    assert 'kis-card-foot' not in card


def test_trake_v5_semantic_peak_controller_preserved():
    js = (ROOT / 'ui' / 'app.js').read_text(encoding='utf-8')
    assert "trake-ui-v9-exact-export-job-2026-08-20" in js
    assert 'data-semantic-peak="1"' in js
    assert 'SINGLE CLICK = SELECT' in js
    assert 'DOUBLE CLICK = OPEN' in js


def test_rejected_name_specific_router_not_present():
    routing = (ROOT / 'src' / 'tasks' / 'kis' / 'routing.py').read_text(encoding='utf-8').lower()
    text_utils = (ROOT / 'src' / 'tasks' / 'kis' / 'text_utils.py').read_text(encoding='utf-8').lower()
    blob = routing + '\n' + text_utils
    assert 'extract_name' not in blob
    assert 'unquoted_name' not in blob
    assert 'named_entity_name' not in blob
