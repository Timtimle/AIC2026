from __future__ import annotations

import difflib
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .text_utils import normalize_search_text


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "being", "been",
    "of", "in", "on", "at", "to", "for", "with", "and", "or", "while",
    "from", "by", "near", "around", "shows", "showing", "person", "people",
}


def _tokens(text: str) -> list[str]:
    values = normalize_search_text(text).split()
    return [token for token in values if len(token) >= 2 and token not in _STOPWORDS]


def _fts_quote(token: str) -> str:
    return '"' + token.replace('"', "") + '"'


class AuxiliaryTextIndex:
    """SQLite FTS5 side index for OCR, ASR/transcripts and captions.

    Schema v6 keeps Unicode-aware accent-insensitive normalized text, splits
    generic alpha/digit boundaries (e.g. HTV9 -> HTV 9), preserves non-Latin
    scripts, stores ASR timestamps, and keeps a compact trigram side index so
    OCR spacing/merging errors are searchable. Older databases remain readable;
    the OCR scorer degrades gracefully until the index is rebuilt.
    """

    def __init__(self, project_root: Path, db_path: str, metadata: list[dict[str, Any]]) -> None:
        self.project_root = Path(project_root).resolve()
        path = Path(db_path)
        self.path = path if path.is_absolute() else self.project_root / path
        self.metadata = metadata
        self.ready = False
        self.modalities: set[str] = set()
        self.schema_version = 0
        self.has_text_norm = False
        self.has_text_compact = False
        self.has_trigram = False
        self.has_timestamps = False
        self._local = threading.local()
        if not self.path.exists():
            return
        try:
            with sqlite3.connect(self.path) as conn:
                conn.execute("SELECT 1 FROM records LIMIT 1").fetchone()
                columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(records)")}
                self.has_text_norm = "text_norm" in columns
                self.has_text_compact = "text_compact" in columns
                self.has_timestamps = all(name in columns for name in ("timestamp_seconds", "start_sec", "end_sec"))
                tables = {
                    str(row[0])
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                    if row and row[0]
                }
                self.has_trigram = "records_trigram" in tables
                rows = conn.execute("SELECT DISTINCT modality FROM records").fetchall()
                self.modalities = {str(row[0]) for row in rows if row and row[0]}
                try:
                    row = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
                    self.schema_version = int(row[0]) if row else (2 if self.has_text_norm else 1)
                except Exception:
                    self.schema_version = 2 if self.has_text_norm else 1
            self.ready = True
        except Exception:
            self.ready = False

    def _connection(self) -> sqlite3.Connection:
        """One read-only SQLite connection per worker thread.

        The old hot path opened a new connection for every FTS query (often
        multiple times per user search). UI searches run in a small thread pool,
        so thread-local persistent connections remove repeated open/PRAGMA work
        while remaining SQLite-thread safe.
        """
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        uri = self.path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-65536")  # ~64 MiB per active worker
        try:
            conn.execute("PRAGMA mmap_size=268435456")
        except Exception:
            pass
        self._local.conn = conn
        return conn

    def has(self, modality: str) -> bool:
        return self.ready and modality in self.modalities

    def _run_fts(
        self,
        match_query: str,
        mods: list[str],
        limit: int,
    ) -> list[tuple[Any, ...]]:
        placeholders = ",".join("?" for _ in mods)
        sql = (
            "SELECT r.row_index, r.video_id, r.keyframe_id, r.modality, r.text, "
            + ("r.text_norm, " if self.has_text_norm else "r.text, ")
            + "bm25(records_fts) AS rank_score "
            + (", r.timestamp_seconds, r.start_sec, r.end_sec " if self.has_timestamps else " ")
            + "FROM records_fts JOIN records AS r ON r.id = records_fts.rowid "
            f"WHERE records_fts MATCH ? AND r.modality IN ({placeholders}) "
            "ORDER BY rank_score LIMIT ?"
        )
        try:
            return self._connection().execute(sql, [match_query, *mods, int(limit)]).fetchall()
        except sqlite3.OperationalError:
            return []

    def _run_trigram(
        self,
        match_query: str,
        mods: list[str],
        limit: int,
    ) -> list[tuple[Any, ...]]:
        if not self.has_trigram:
            return []
        placeholders = ",".join("?" for _ in mods)
        sql = (
            "SELECT r.row_index, r.video_id, r.keyframe_id, r.modality, r.text, "
            + ("r.text_norm, " if self.has_text_norm else "r.text, ")
            + "bm25(records_trigram) AS rank_score "
            + (", r.timestamp_seconds, r.start_sec, r.end_sec " if self.has_timestamps else " ")
            + "FROM records_trigram JOIN records AS r ON r.id = records_trigram.rowid "
            f"WHERE records_trigram MATCH ? AND r.modality IN ({placeholders}) "
            "ORDER BY rank_score LIMIT ?"
        )
        try:
            return self._connection().execute(sql, [match_query, *mods, int(limit)]).fetchall()
        except sqlite3.OperationalError:
            return []

    def _rows_to_output(self, rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        seen: set[int] = set()
        for position, raw in enumerate(rows, start=1):
            try:
                index = int(raw[0])
            except Exception:
                continue
            if index in seen or index < 0 or index >= len(self.metadata):
                continue
            seen.add(index)
            item = dict(self.metadata[index])
            item.update(
                index=index,
                text_modality=str(raw[3]),
                text_evidence=str(raw[4]),
                text_norm=str(raw[5]),
                text_bm25=float(raw[6]),
                cosine_score=1.0 / float(position),
            )
            if self.has_timestamps and len(raw) >= 10:
                item["text_timestamp_seconds"] = raw[7]
                item["text_start_sec"] = raw[8]
                item["text_end_sec"] = raw[9]
            output.append(item)
        return output

    def evidence_for_row_indices(
        self,
        row_indices: Iterable[int],
        modalities: Iterable[str],
        *,
        limit: int = 64,
    ) -> list[dict[str, Any]]:
        """Fetch OCR/ASR evidence already anchored to known metadata rows.

        This is intentionally *not* a semantic search. Q&A first localizes the
        answer moment visually, then uses this fast indexed lookup to expose
        text attached to that temporal neighborhood even when the answer text
        has no lexical overlap with the question (for example a person's name
        in a lower-third).

        The method is additive and does not change KIS/TRAKE retrieval. It uses
        the existing ``idx_records_row`` B-tree, performs no model inference,
        and keeps all modalities at the same row instead of deduplicating them.
        """
        if not self.ready:
            return []

        mods = [str(value) for value in modalities if self.has(str(value))]
        if not mods:
            return []

        indices: list[int] = []
        seen_indices: set[int] = set()
        for value in row_indices:
            try:
                idx = int(value)
            except Exception:
                continue
            if idx < 0 or idx >= len(self.metadata) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            indices.append(idx)

        if not indices:
            return []

        # SQLite commonly supports >=999 bound variables. Q&A temporal windows
        # are normally <200 rows, but chunking keeps this method safe for custom
        # settings without changing the database schema.
        max_rows = max(1, int(limit))
        raw_rows: list[tuple[Any, ...]] = []
        chunk_size = 800
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start : start + chunk_size]
            row_marks = ",".join("?" for _ in chunk)
            mod_marks = ",".join("?" for _ in mods)
            sql = (
                "SELECT r.row_index, r.video_id, r.keyframe_id, r.modality, r.text, "
                + ("r.text_norm, " if self.has_text_norm else "r.text, ")
                + "0.0 AS rank_score "
                + (", r.timestamp_seconds, r.start_sec, r.end_sec " if self.has_timestamps else " ")
                + f"FROM records AS r WHERE r.row_index IN ({row_marks}) "
                + f"AND r.modality IN ({mod_marks})"
            )
            try:
                raw_rows.extend(self._connection().execute(sql, [*chunk, *mods]).fetchall())
            except sqlite3.OperationalError:
                continue
            if len(raw_rows) >= max_rows * 4:
                break

        order = {idx: pos for pos, idx in enumerate(indices)}
        raw_rows.sort(key=lambda row: (order.get(int(row[0]), 10**9), str(row[3])))

        output: list[dict[str, Any]] = []
        seen_records: set[tuple[int, str, str]] = set()
        for raw in raw_rows:
            try:
                index = int(raw[0])
            except Exception:
                continue
            modality = str(raw[3])
            text = str(raw[4])
            dedupe_key = (index, modality, text)
            if dedupe_key in seen_records:
                continue
            seen_records.add(dedupe_key)

            item = dict(self.metadata[index])
            item.update(
                index=index,
                video_id=str(raw[1]),
                keyframe_id=str(raw[2] or item.get("keyframe_id") or ""),
                text_modality=modality,
                text_evidence=text,
                text_norm=str(raw[5]),
                text_bm25=0.0,
                cosine_score=0.0,
            )
            if self.has_timestamps and len(raw) >= 10:
                item["text_timestamp_seconds"] = raw[7]
                item["text_start_sec"] = raw[8]
                item["text_end_sec"] = raw[9]
            output.append(item)
            if len(output) >= max_rows:
                break
        return output

    def search(
        self,
        query: str,
        modalities: Iterable[str],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        mods = [str(value) for value in modalities if self.has(str(value))]
        tokens = _tokens(query)
        if not mods or not tokens:
            return []

        and_query = " AND ".join(_fts_quote(token) for token in tokens[:12])
        or_query = " OR ".join(_fts_quote(token) for token in tokens[:12])
        rows = self._run_fts(and_query, mods, int(top_k))
        if len(rows) < min(20, int(top_k)):
            # Merge rather than replace: an exact/AND hit must never disappear
            # just because the broad OR fallback returned many generic matches.
            merged = list(rows)
            seen_ids = {int(row[0]) for row in rows if row}
            for raw in self._run_fts(or_query, mods, int(top_k) * 2):
                try:
                    idx = int(raw[0])
                except Exception:
                    continue
                if idx not in seen_ids:
                    merged.append(raw)
                    seen_ids.add(idx)
                if len(merged) >= int(top_k):
                    break
            rows = merged
        return self._rows_to_output(rows[: int(top_k)])

    def search_ocr(self, query: str, *, top_k: int) -> list[dict[str, Any]]:
        """General OCR retrieval with adaptive co-occurrence scoring.

        Natural-language KIS queries mix two kinds of words:
          * literal strings that may actually be visible in a frame; and
          * semantic wrapper/context words that belong to the description.

        Hard-coding semantic words ("director", "presenter", brand names, ...)
        is brittle and benchmark-specific. Instead this scorer asks a general
        question: *which subset of the query actually co-occurs in OCR evidence?*

        Retrieval is broad (phrase / AND / OR). Candidates are then ranked by
        IDF-like token support estimated from the candidate pool. Coverage is
        relative to the strongest co-occurring support found for this query,
        so words that do not occur with the literal anchors do not incorrectly
        demote the correct frame. Exact literal phrases still receive the
        strongest bonus.
        """
        if not self.has("ocr"):
            return []

        needle = normalize_search_text(query)
        raw_tokens = [
            tok for tok in needle.split()
            if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS
        ]
        # Preserve query order but remove duplicates. Repeated OCR words should
        # not inflate support simply because the natural-language query repeats
        # them.
        tokens: list[str] = []
        seen_tokens: set[str] = set()
        for tok in raw_tokens[:32]:
            if tok not in seen_tokens:
                seen_tokens.add(tok)
                tokens.append(tok)
        if not tokens:
            return []

        # Retrieval also includes compact alpha<->digit variants so a new query
        # normalization (HTV9 -> HTV 9) remains backward-compatible with older
        # OCR indexes that may have stored the compact token ``htv9``. Scoring
        # still uses only the canonical split tokens above.
        retrieval_terms = list(tokens)
        for i in range(len(tokens) - 1):
            left, right = tokens[i], tokens[i + 1]
            if (left.isalpha() and right.isdigit()) or (left.isdigit() and right.isalpha()):
                retrieval_terms.append(left + right)
        for i in range(len(tokens) - 2):
            a, b, c = tokens[i], tokens[i + 1], tokens[i + 2]
            if (a.isalpha() and b.isdigit() and c.isalpha()) or (
                a.isdigit() and b.isalpha() and c.isdigit()
            ):
                retrieval_terms.append(a + b + c)
        retrieval_terms = list(dict.fromkeys(retrieval_terms))[:32]

        # A larger pool is cheap with FTS5 and is important for natural-language
        # queries whose full AND expression is intentionally too strict.
        candidate_limit = max(int(top_k) * 12, 1200)
        match_queries: list[str] = []
        if len(tokens) >= 2:
            match_queries.append('"' + " ".join(tokens[:24]) + '"')
        match_queries.append(" AND ".join(_fts_quote(tok) for tok in tokens[:24]))
        match_queries.append(" OR ".join(_fts_quote(tok) for tok in retrieval_terms))

        raw_by_index: dict[int, tuple[Any, ...]] = {}
        for match_query in match_queries:
            if not match_query:
                continue
            for raw in self._run_fts(match_query, ["ocr"], candidate_limit):
                try:
                    idx = int(raw[0])
                except Exception:
                    continue
                # Keep the first occurrence because phrase/AND hits are issued
                # before OR and therefore retain their stronger BM25 context.
                raw_by_index.setdefault(idx, raw)

        # Schema-v4 spacing-agnostic retrieval. OCR frequently produces
        # ``tuoitreTV`` while the user types ``tuoi tre TV`` (or the reverse).
        # Trigram search supplies those candidates without any brand/language
        # rules. Adjacent token concatenations improve phrase precision.
        if self.has_trigram:
            compact_terms: list[str] = []
            for tok in tokens:
                if len(tok) >= 3:
                    compact_terms.append(tok)
            for span in (2, 3, 4):
                for i in range(0, max(0, len(tokens) - span + 1)):
                    compact = "".join(tokens[i : i + span])
                    if len(compact) >= 5:
                        compact_terms.append(compact)
            compact_terms = list(dict.fromkeys(compact_terms))[:40]
            if compact_terms:
                tri_query = " OR ".join(_fts_quote(term) for term in compact_terms)
                for raw in self._run_trigram(tri_query, ["ocr"], candidate_limit):
                    try:
                        idx = int(raw[0])
                    except Exception:
                        continue
                    raw_by_index.setdefault(idx, raw)

        if not raw_by_index:
            return []

        # Materialize candidate token sets once, then estimate token rarity from
        # THIS query's candidate pool. This is fast, requires no schema change,
        # and automatically adapts to arbitrary languages/content domains.
        prepared: list[tuple[tuple[Any, ...], str, str, set[str], list[str]]] = []
        pool_df = {tok: 0 for tok in tokens}
        for raw in raw_by_index.values():
            evidence = str(raw[4])
            evidence_norm = normalize_search_text(raw[5] if self.has_text_norm else evidence)
            evidence_compact = evidence_norm.replace(" ", "")
            evidence_list = evidence_norm.split()
            evidence_set = set(evidence_list)
            prepared.append((raw, evidence_norm, evidence_compact, evidence_set, evidence_list))
            for tok in tokens:
                # Four-character substring containment safely covers many OCR
                # merge/split errors without making short tokens such as "tv"
                # match almost everywhere.
                if tok in evidence_set or (len(tok) >= 4 and tok in evidence_compact):
                    pool_df[tok] += 1

        pool_size = max(1, len(prepared))
        # Candidate-pool IDF: common station/watermark tokens contribute less;
        # rare names, IDs, dates and literal words contribute more. Tokens not
        # present anywhere receive zero weight rather than hurting coverage.
        token_weight: dict[str, float] = {}
        for tok in tokens:
            df = pool_df.get(tok, 0)
            if df <= 0:
                token_weight[tok] = 0.0
            else:
                token_weight[tok] = 1.0 + min(4.0, math.log((pool_size + 1.0) / (df + 1.0)))

        def longest_ordered_run(query_tokens: list[str], evidence_tokens: list[str]) -> int:
            if not query_tokens or not evidence_tokens:
                return 0
            # Longest contiguous query-token run that appears as an ordered
            # subsequence in OCR evidence. OCR may insert labels/noise between
            # names, so evidence tokens need not be contiguous.
            best = 0
            for start in range(len(query_tokens)):
                pos = 0
                matched = 0
                for qtok in query_tokens[start:]:
                    while pos < len(evidence_tokens) and evidence_tokens[pos] != qtok:
                        pos += 1
                    if pos >= len(evidence_tokens):
                        break
                    matched += 1
                    pos += 1
                    best = max(best, matched)
            return best

        support_rows: list[
            tuple[float, int, tuple[Any, ...], str, str, set[str], list[str]]
        ] = []
        max_support = 0.0
        max_matched = 0
        for raw, evidence_norm, evidence_compact, evidence_set, evidence_list in prepared:
            matched_tokens = [
                tok for tok in tokens
                if tok in evidence_set or (len(tok) >= 4 and tok in evidence_compact)
            ]
            support = sum(token_weight[tok] for tok in matched_tokens)

            # Spacing-agnostic adjacent phrase support. This rewards evidence
            # like ``tuoitretv`` for query ``tuoi tre tv`` without hard-coding
            # the brand or language. Limit the bonus so word evidence remains
            # the primary signal.
            compact_phrase_bonus = 0.0
            for span in (2, 3, 4):
                for i in range(0, max(0, len(tokens) - span + 1)):
                    compact = "".join(tokens[i : i + span])
                    if len(compact) >= 5 and compact in evidence_compact:
                        compact_phrase_bonus += min(2.0, 0.35 * span)
            support += min(3.0, compact_phrase_bonus)

            max_support = max(max_support, support)
            max_matched = max(max_matched, len(matched_tokens))
            support_rows.append((support, len(matched_tokens), raw, evidence_norm, evidence_compact, evidence_set, evidence_list))

        if max_support <= 0.0:
            return []

        total_query_weight = sum(weight for weight in token_weight.values() if weight > 0.0)
        total_supported_tokens = sum(1 for tok in tokens if token_weight[tok] > 0.0)

        scored: list[tuple[float, tuple[Any, ...], dict[str, Any]]] = []
        for support, matched_count, raw, evidence_norm, evidence_compact, evidence_set, evidence_list in support_rows:
            if support <= 0.0:
                continue

            matched_tokens = [
                tok for tok in tokens
                if tok in evidence_set or (len(tok) >= 4 and tok in evidence_compact)
            ]
            raw_coverage = matched_count / max(1, len(tokens))
            supported_coverage = matched_count / max(1, total_supported_tokens)
            adaptive_coverage = support / max_support
            weighted_query_coverage = support / max(1e-9, total_query_weight)

            needle_compact = needle.replace(" ", "")
            compact_exact = bool(
                len(needle_compact) >= 5 and needle_compact in evidence_compact
            )
            exact = bool((needle and needle in evidence_norm) or compact_exact)
            fuzzy = difflib.SequenceMatcher(None, needle, evidence_norm).ratio() if evidence_norm else 0.0
            ordered_run = longest_ordered_run(tokens, evidence_list)
            ordered_ratio = ordered_run / max(1, min(len(tokens), max_matched))

            # Absolute evidence gate: a long natural-language query should not
            # turn a frame matching one accidental word into a high-confidence
            # OCR rescue merely because it is the best of a bad candidate pool.
            if len(tokens) <= 1:
                min_high_matches = 1
            elif len(tokens) <= 4:
                min_high_matches = 2
            else:
                min_high_matches = 3

            high_confidence = bool(
                exact
                or (
                    adaptive_coverage >= 0.96
                    and matched_count >= min_high_matches
                    and support >= 3.0
                )
            )
            strong = bool(
                high_confidence
                or (
                    adaptive_coverage >= 0.82
                    and matched_count >= min(2, min_high_matches)
                )
                or fuzzy >= 0.82
            )

            # Weak OR-only noise is retained only when it has meaningful
            # co-occurrence/fuzzy evidence. This prevents OCR from polluting a
            # strong visual result on generic natural-language queries.
            if not strong and adaptive_coverage < 0.45 and fuzzy < 0.60:
                continue

            bm25 = float(raw[6])
            quality = (
                (10.0 if exact else 0.0)
                + 5.5 * adaptive_coverage
                + 2.0 * weighted_query_coverage
                + 1.5 * ordered_ratio
                + 1.25 * fuzzy
                + 0.15 * min(matched_count, 8)
                + 0.001 * (-bm25)
            )
            meta = {
                "text_match_exact": exact,
                "text_match_compact_exact": compact_exact,
                "text_match_strong": strong,
                "text_match_high_confidence": high_confidence,
                # Backward-compatible field used by the pipeline. It now means
                # adaptive OCR coverage relative to the strongest co-occurring
                # evidence for this query, which is the robust quantity needed
                # for natural-language OCR queries.
                "text_token_coverage": round(adaptive_coverage, 6),
                "text_raw_query_coverage": round(raw_coverage, 6),
                "text_supported_query_coverage": round(supported_coverage, 6),
                "text_weighted_query_coverage": round(weighted_query_coverage, 6),
                "text_matched_tokens": int(matched_count),
                "text_max_matched_tokens": int(max_matched),
                "text_matched_token_list": matched_tokens,
                "text_ordered_ratio": round(ordered_ratio, 6),
                "text_fuzzy_ratio": round(fuzzy, 6),
                "text_match_quality": float(quality),
            }
            scored.append((quality, raw, meta))

        scored.sort(key=lambda item: item[0], reverse=True)
        output: list[dict[str, Any]] = []
        seen: set[int] = set()
        for position, (_, raw, match_meta) in enumerate(scored, start=1):
            try:
                index = int(raw[0])
            except Exception:
                continue
            if index in seen or index < 0 or index >= len(self.metadata):
                continue
            seen.add(index)
            item = dict(self.metadata[index])
            item.update(
                index=index,
                text_modality="ocr",
                text_evidence=str(raw[4]),
                text_norm=str(raw[5]),
                text_bm25=float(raw[6]),
                cosine_score=1.0 / float(position),
                **match_meta,
            )
            output.append(item)
            if len(output) >= int(top_k):
                break
        return output
