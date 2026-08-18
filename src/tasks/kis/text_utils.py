from __future__ import annotations

import re
import unicodedata

_QUOTE_RE = re.compile(r'["“”\'‘’]([^"“”\'‘’]{2,})["“”\'‘’]')
_TOKEN_RE = re.compile(r"[^\W_]+(?:[./:_-][^\W_]+)*", re.UNICODE)

# Words that describe the fact that text is visible, but are normally not part
# of the text itself. They are removed only when no explicit quoted phrase is
# available.
_OCR_BOILERPLATE = {
    # Generic natural-language wrappers. Keep domain/content nouns such as
    # "news", "logo", "credit", "director", etc. out of this list: whether
    # they are literal OCR evidence is decided adaptively by the index search,
    # not by hand-written per-case rules.
    # English
    "a", "an", "the", "frame", "screen", "image", "video",
    "shows", "show", "showing", "displays", "display", "displaying", "visible",
    "text", "word", "words", "letters", "letter", "written", "reads", "read",
    "says", "say", "with", "on", "in", "has", "having",
    "sign", "signboard", "poster", "banner", "logo", "label", "caption",
    "title", "credit", "credits",
    # Vietnamese
    "khung", "hinh", "màn", "man", "anh", "video", "cho", "thay",
    "hiển", "hien", "thị", "thi", "có", "co", "dòng", "dong", "chữ",
    "chu", "văn", "van", "bản", "ban", "ghi", "viết", "viet", "đọc",
    "doc", "nội", "noi", "dung", "biển", "bien", "bảng", "bang",
    "hiệu", "hieu", "tiêu", "tieu", "đề", "de", "phụ", "phu",
}


def normalize_search_text(value: str) -> str:
    """Aggressive search normalization for OCR text.

    - Unicode NFKD
    - strip combining accents
    - map Vietnamese đ/Đ -> d
    - casefold
    - collapse punctuation/whitespace

    The original OCR string is still stored for display; this normalized form
    is only for matching. It intentionally makes Vietnamese accent-insensitive.
    """
    text = str(value or "").replace("Đ", "D").replace("đ", "d")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    # OCR engines frequently alternate between compact and spaced channel /
    # product identifiers (HTV9 vs HTV 9, VTV7HD vs VTV 7 HD). Splitting
    # letter<->digit boundaries makes both forms searchable without any
    # channel-specific rules.
    text = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def extract_quoted_phrases(value: str) -> list[str]:
    return [" ".join(match.split()) for match in _QUOTE_RE.findall(str(value or "")) if match.strip()]


def _looks_title_token(token: str) -> bool:
    letters = [ch for ch in token if ch.isalpha()]
    if not letters:
        return False
    return letters[0].isupper() and any(ch.islower() for ch in letters[1:])


def _literal_like_text(source: str) -> str:
    """Extract language-agnostic visible-text anchors from natural prose.

    This intentionally does NOT know words such as "director", "presenter",
    channel names, brands, or any benchmark-specific vocabulary. It only uses
    orthographic evidence that users commonly preserve when describing literal
    text: quoted text (handled by the caller), acronyms/identifiers containing
    capitals or digits, and multi-token Proper-Name-like runs.

    The visual retriever still receives the full natural-language query; this
    function is only for the OCR side branch.
    """
    raw_tokens = _TOKEN_RE.findall(str(source or ""))
    if not raw_tokens:
        return ""

    chosen: list[str] = []
    title_run: list[str] = []
    has_strong_single = False

    def flush_title_run() -> None:
        nonlocal title_run
        if len(title_run) >= 2:
            chosen.extend(title_run)
        title_run = []

    for raw in raw_tokens:
        norm = normalize_search_text(raw)
        norm_parts = [tok for tok in norm.split() if tok and tok not in _OCR_BOILERPLATE]
        if not norm_parts:
            flush_title_run()
            continue

        has_digit = any(ch.isdigit() for ch in raw)
        letters = [ch for ch in raw if ch.isalpha()]
        is_acronym = len(letters) >= 2 and all(ch.isupper() for ch in letters)
        is_identifier = has_digit or is_acronym or any(ch in raw for ch in "./:_-")

        if is_identifier:
            flush_title_run()
            chosen.append(raw)
            # One strong identifier can be the entire visible-text target
            # (POLICE, EXIT, 51F-123.45, HTV9). Very short acronyms like TV
            # are not sufficient alone; fallback context may contain the brand.
            if has_digit or any(ch in raw for ch in "./:_-") or len(letters) >= 4:
                has_strong_single = True
            continue

        if _looks_title_token(raw):
            title_run.append(raw)
        else:
            flush_title_run()

    flush_title_run()

    # Preserve first occurrence order and require enough evidence before
    # dropping the surrounding natural-language text. A single capitalized
    # sentence-start token should never hijack OCR retrieval.
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in chosen:
        for token in normalize_search_text(raw).split():
            if token in _OCR_BOILERPLATE or token in seen:
                continue
            seen.add(token)
            normalized.append(token)
    return " ".join(normalized) if (len(normalized) >= 2 or has_strong_single) else ""


def extract_ocr_search_text(query_original: str, query_anchor: str | None = None) -> str:
    """Build a general OCR lookup query without per-case semantic rules.

    Priority:
      1. Explicit quoted literal text from the ORIGINAL query.
      2. Orthographically literal-looking anchors (IDs/acronyms/proper names).
      3. Generic content-word fallback from the original query.

    Crucially, OCR never depends on a translated visual rewrite when original
    user text is available. This keeps Vietnamese/Japanese/etc. visible text
    from being translated away before lookup.
    """
    for source in (query_original, query_anchor or ""):
        quoted = extract_quoted_phrases(source)
        if quoted:
            return " ".join(quoted)

    source = str(query_original or query_anchor or "")
    literal_like = _literal_like_text(source)
    if literal_like:
        return literal_like

    norm = normalize_search_text(source)
    kept = [tok for tok in norm.split() if tok not in _OCR_BOILERPLATE]
    return " ".join(kept) if kept else source.strip()
