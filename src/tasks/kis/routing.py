from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .text_utils import extract_ocr_search_text, has_literal_text_anchor


@dataclass(slots=True)
class QueryRoute:
    ocr: bool = False
    speech: bool = False
    count: bool = False
    color: bool = False
    spatial: bool = False
    long_query: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


_OCR_PATTERNS = (
    # English visible-text intent.
    r"\b(?:text|word|words|letters?|written|reads?|sign|signboard|poster|banner|logo|label|license plate|number plate|jersey number|shirt says|credit|credits|lower[- ]third|subtitle|title card|watermark)\b",
    # Vietnamese visible-text intent. Keep both accented and common ASCII typing.
    r"\b(?:chữ|chu|dòng chữ|dong chu|văn bản|van ban|ghi|viết|viet|bảng hiệu|bang hieu|biển hiệu|bien hieu|biển số|bien so|phụ đề|phu de|tiêu đề|tieu de|logo|watermark)\b",
    r'["“”\'‘’][^"“”\'‘’]{2,}["“”\'‘’]',
)
_SPEECH_PATTERNS = (
    r"\b(?:speaks?|talks?|talking|discusses?|mentions?|announces?|says?|interview|speech|reporter|narrator|news about|talks about)\b",
    r"\b(?:nói|noi|phát biểu|phat bieu|phỏng vấn|phong van|thảo luận|thao luan|đề cập|de cap)\b",
)
_COLOR_WORDS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "black",
    "white", "gray", "grey", "brown", "gold", "silver", "cyan", "beige",
    "đỏ", "do", "xanh", "vàng", "vang", "cam", "tím", "tim", "hồng", "hong",
    "đen", "den", "trắng", "trang", "nâu", "nau",
}
_SPATIAL_WORDS = {
    "left", "right", "above", "below", "under", "over", "behind", "beside",
    "next", "between", "inside", "outside", "near", "front", "rear", "middle",
    "center", "corner", "around", "surrounded", "attached", "mounted",
}
_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
    "một", "mot", "hai", "ba", "bốn", "bon", "năm", "nam", "sáu", "sau",
    "bảy", "bay", "tám", "tam", "chín", "chin", "mười", "muoi",
}


def route_query(text: str) -> QueryRoute:
    normalized = " ".join(str(text or "").strip().lower().split())
    tokens = set(re.findall(r"[\wÀ-ỹ]+", normalized, flags=re.UNICODE))
    return QueryRoute(
        ocr=(
            any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in _OCR_PATTERNS)
            or has_literal_text_anchor(text)
        ),
        speech=any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in _SPEECH_PATTERNS),
        count=bool(tokens & _NUMBER_WORDS) or bool(re.search(r"\b\d+\b", normalized)),
        color=bool(tokens & _COLOR_WORDS),
        spatial=bool(tokens & _SPATIAL_WORDS),
        long_query=len(tokens) >= 20,
    )


__all__ = ["QueryRoute", "route_query", "extract_ocr_search_text", "has_literal_text_anchor"]
