# AIC2026 KIS OCR General Fix v4

This replaces per-case OCR query hacks with a general retrieval design.

## General query planning
1. Explicit quoted text is kept literal.
2. Otherwise, language-agnostic literal-looking anchors are extracted:
   - IDs / numbers / alpha-digit strings
   - acronyms
   - multi-token Proper-Name-like spans
3. If there is no strong literal-looking span, use generic content-word fallback.
4. No semantic rules for `director`, `presenter`, brands, channels, people, etc.

## General OCR ranking
- Broad phrase / AND / OR FTS retrieval.
- Query-adaptive co-occurrence scoring:
  irrelevant wrapper/context words do not automatically lower the best literal hit.
- Candidate-pool rarity weighting.
- Absolute evidence gate prevents one accidental word from becoming a high-confidence rescue.
- Exact and high-confidence OCR evidence can rescue visual ranking.

## OCR merge/split robustness
Schema v4 adds a compact FTS5 trigram side index:
- HTV9 <-> HTV 9
- tuoitreTV <-> tuoi tre TV
- other OCR word merge/split differences

Older v1-v3 indexes still load. Rebuilding is recommended to enable trigram recall:

    python scripts\build_kis_text_index.py --auto --replace

## QA
- All KIS unit tests: 17 passed.
- Current real OCR corpus:
  - natural HTV9 / Hoàn Phúc / Phạm Thanh / Mỹ Khôi query -> L21_V013 KF264 rank #1
  - HTV / Hoàn Phúc / Phạm Thanh / Hồng Loan -> L21_V024 rank #1
  - HTV7 / Hoàn Phúc / Mạnh Cường / Phong Linh -> L22_V030 rank #1
  - HTV7 / Hoàn Phúc / Thiên Vũ / Mỹ Khôi -> L22_V013 rank #1
  - natural Tuổi Trẻ TV logo query retrieves a tuoitreTV OCR frame at #1
  - POLICE natural query gives exact OCR matches

The included optional temp SQLite index was rebuilt from the current provisional OCR JSONL.
When a newer OCR corpus is generated later, replace data\ocr\ocr.jsonl and rebuild the index.
