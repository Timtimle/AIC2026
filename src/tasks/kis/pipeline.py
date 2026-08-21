from __future__ import annotations

import copy
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.retrieval.config import RetrievalConfig
from src.retrieval.fusion import add_display_fields, anchor_safe_fusion, select_diverse_results
from src.retrieval.query import QueryProcessor
from src.retrieval.siglip import SigLIPBackend

from .config import KISConfig
from .fusion import multimodal_rrf, query_adaptive_auxiliary_weights
from .metadata import FrameMappingResolver
from .object_branch import ObjectRetrievalBranch
from .pe_backend import PECoreBackend
from .refine import NeighborRefiner
from .routing import extract_ocr_search_text, route_query
from .text_index import AuxiliaryTextIndex
from .temporal import TemporalKISRetriever, choose_scoring_plan


_VIETNAMESE_CHARS = set(
    "ăâđêôơư"
    "áàảãạấầẩẫậắằẳẵặ"
    "éèẻẽẹếềểễệ"
    "íìỉĩị"
    "óòỏõọốồổỗộớờởỡợ"
    "úùủũụứừửữự"
    "ýỳỷỹỵ"
    "ĂÂĐÊÔƠƯ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶ"
    "ÉÈẺẼẸẾỀỂỄỆ"
    "ÍÌỈĨỊ"
    "ÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢ"
    "ÚÙỦŨỤỨỪỬỮỰ"
    "ÝỲỶỸỴ"
)

_VI_COMMON_ASCII = {
    "mot", "nguoi", "dang", "trong", "tren", "duoi", "voi", "khong",
    "sau", "truoc", "canh", "nhieu", "chiec", "nhung", "duong", "xe",
    "may", "ban", "phong", "hoi", "truong", "cat", "nau", "chien",
    "lam", "cho", "vao", "ra", "tu", "den", "mac", "cam", "dung",
    "ngoi", "nam", "di", "chay", "nhin", "mau", "do", "xanh",
}


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def looks_vietnamese(text: str) -> bool:
    if any(ch in _VIETNAMESE_CHARS for ch in text):
        return True
    tokens = re.findall(r"[A-Za-z]+", text.casefold())
    return sum(token in _VI_COMMON_ASCII for token in tokens) >= 3


def _extract_json_object(text: str) -> dict[str, Any]:
    text = str(text or "").strip()
    if not text:
        raise RuntimeError("empty OpenAI response")
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        try:
            value = json.loads(match.group(1))
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    raise RuntimeError("OpenAI translation response is not valid JSON")


class KISPipeline:
    """Research-grounded, competition-safe Textual KIS pipeline.

    The always-available path is SigLIP2. OCR/ASR/caption, object retrieval,
    PE-Core and local refinement are independent low-weight rescue branches.
    Missing optional indexes never make KIS unavailable.
    """

    def __init__(
        self,
        config: KISConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
        retrieval_engine=None,
    ) -> None:
        self.config = config or KISConfig.for_profile("competition")

        rcfg = retrieval_config or (retrieval_engine.config if retrieval_engine is not None else RetrievalConfig())
        rcfg.branch_top_k = max(int(self.config.branch_top_k), 1)
        rcfg.final_top_k = max(int(self.config.candidate_pool), 1)
        rcfg.max_frames_per_video = None
        rcfg.enable_qwen_expansion = bool(self.config.use_query_expansion)
        self.retrieval_config = rcfg
        self.project_root = Path(rcfg.project_root).resolve()
        self.retrieval_engine = retrieval_engine

        # The API server injects one shared RetrievalEngine so KIS and TRAKE do
        # not load duplicate SigLIP model/index copies. Standalone CLI use keeps
        # backward compatibility and creates its own backend.
        self.siglip = retrieval_engine.siglip if retrieval_engine is not None else SigLIPBackend(rcfg)
        self.query = retrieval_engine.query if retrieval_engine is not None else QueryProcessor(rcfg)
        self.mapping = FrameMappingResolver(
            self.project_root,
            self.siglip.metadata,
            mapping_dir=self.config.mapping_dir,
            media_info_dir=self.config.media_info_dir,
            preload_mapping=bool(self.config.preload_frame_mapping),
        )

        # Optional branches are instantiated only when enabled. This matters in
        # a live competition: the fast profile must not even mmap/load indexes
        # that it will never query.
        # Optional branches can also be shared through the injected retrieval
        # engine. This prevents KIS + TRAKE from materializing a second PE-Core
        # fp32 bank (~700 MiB) or opening duplicate text/object runtimes.
        def shared_optional(attr: str, factory):
            if retrieval_engine is None:
                return factory()
            existing = getattr(retrieval_engine, attr, None)
            if existing is not None:
                return existing
            value = factory()
            setattr(retrieval_engine, attr, value)
            return value

        self.objects = (
            shared_optional(
                "_aic_object_branch",
                lambda: ObjectRetrievalBranch(
                    self.project_root,
                    self.siglip.metadata,
                    min_score=self.config.object_min_score,
                    max_constraints=self.config.object_max_constraints,
                ),
            )
            if self.config.use_object_branch
            else None
        )
        self.text_index = (
            shared_optional(
                "_aic_text_index",
                lambda: AuxiliaryTextIndex(
                    self.project_root,
                    self.config.text_index_path,
                    self.siglip.metadata,
                ),
            )
            if self.config.use_text_index
            else None
        )
        self.pe = (
            shared_optional(
                "_aic_pe_core_backend",
                lambda: PECoreBackend(
                    self.project_root,
                    self.siglip.metadata,
                    index_dir=self.config.pe_index_dir,
                    model_name=self.config.pe_model_name,
                    device=self.config.pe_device,
                    chunk_size=rcfg.chunk_size,
                ),
            )
            if self.config.use_pe_core
            else None
        )
        self.neighbor_refiner = (
            NeighborRefiner(self.siglip, self.mapping)
            if self.config.use_neighbor_refine
            else None
        )
        self.temporal_kis = (
            shared_optional(
                "_aic_temporal_kis",
                lambda: TemporalKISRetriever(self.siglip, self.siglip.metadata),
            )
            if self.config.use_temporal_kis
            else None
        )

        self._openai_client = None
        cache_path = Path(self.config.translation_cache_path)
        self._cache_path = (
            cache_path if cache_path.is_absolute() else self.project_root / cache_path
        )
        self._translation_cache: dict[str, dict[str, str]] = {}
        self._load_translation_cache()
        # Exact-query result cache makes repeated operator searches/history
        # revisits effectively instant. It is bounded and process-local so it
        # cannot grow indefinitely or survive an index/config restart.
        self._result_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._result_cache_max = 64

        if self.config.use_text_index:
            if self.text_index is None or not self.text_index.ready:
                print(
                    "[KIS] WARNING: text/OCR branch requested but index is missing. "
                    "Build REAL OCR first with: python scripts/build_kis_ocr.py --build-index"
                )
            elif not self.text_index.has("ocr"):
                print(
                    "[KIS] WARNING: text side-index exists but contains no OCR records. "
                    "Run: python scripts/build_kis_ocr.py --build-index"
                )
            elif int(getattr(self.text_index, "schema_version", 1)) < 2:
                print(
                    "[KIS] WARNING: legacy OCR index schema v1 detected. Rebuild with: "
                    "python scripts/build_kis_text_index.py --auto --replace"
                )

    def _result_cache_get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        value = self._result_cache.get(key)
        if value is None:
            return None
        self._result_cache.move_to_end(key)
        return copy.deepcopy(value)

    def _result_cache_put(self, key: tuple[Any, ...], payload: dict[str, Any]) -> None:
        self._result_cache[key] = copy.deepcopy(payload)
        self._result_cache.move_to_end(key)
        while len(self._result_cache) > self._result_cache_max:
            self._result_cache.popitem(last=False)

    # ------------------------------------------------------------------
    # Language / query preprocessing
    # ------------------------------------------------------------------
    def _cache_key(self, query_vi: str) -> str:
        return f"{self.config.translation_model}\n{_clean(query_vi)}"

    def _load_translation_cache(self) -> None:
        if not self.config.translation_cache_enabled:
            return
        try:
            if self._cache_path.exists():
                payload = json.loads(self._cache_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    self._translation_cache = {
                        str(k): v for k, v in payload.items() if isinstance(v, dict)
                    }
        except Exception as exc:
            print(f"[KIS] WARNING: cannot read translation cache: {exc}")

    def _save_translation_cache(self) -> None:
        if not self.config.translation_cache_enabled:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(self._cache_path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(self._translation_cache, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            tmp.replace(self._cache_path)
        except Exception as exc:
            print(f"[KIS] WARNING: cannot write translation cache: {exc}")

    def _get_openai_client(self):
        if self._openai_client is not None:
            return self._openai_client
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("OpenAI SDK missing. Run: pip install -r requirements.txt") from exc
        self._openai_client = OpenAI(timeout=8.0, max_retries=1)
        return self._openai_client

    def _translate_vi_once(self, query_vi: str) -> tuple[str, str, dict[str, Any]]:
        key = self._cache_key(query_vi)
        cached = self._translation_cache.get(key)
        if cached:
            english_query = _clean(cached.get("english_query"))
            visual_query = _clean(cached.get("visual_query")) or english_query
            if english_query:
                return english_query, visual_query, {
                    "input_language": "vi",
                    "translation_provider": "persistent_cache",
                    "translation_model": str(self.config.translation_model),
                    "anchor_query": english_query,
                    "visual_query": visual_query,
                    "api_translation_used": False,
                    "translation_cache_hit": True,
                    "translation_error": None,
                }

        prompt = f"""
You preprocess Vietnamese Textual Known Item Search queries for image/video retrieval.
Return JSON only with exactly these keys:
{{"english_query":"...","visual_query":"..."}}

Rules:
- english_query: faithful natural English translation.
- visual_query: concise English description optimized for visual retrieval.
- Preserve every explicit action, object, exact count, color, attribute, location,
  spatial relation, visible text, named entity, and distinctive visible detail.
- Do not invent facts and do not remove distinctive facts.
- Keep both strings concise.

Vietnamese query:
{query_vi}
""".strip()

        client = self._get_openai_client()
        response = client.responses.create(
            model=str(self.config.translation_model),
            input=prompt,
            # Translation/rewrite is a latency-critical single-step task; no
            # hidden reasoning budget is needed here.
            reasoning={"effort": "none"},
            max_output_tokens=max(32, int(self.config.translation_max_output_tokens)),
        )
        parsed = _extract_json_object(getattr(response, "output_text", "") or "")

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None) if usage is not None else None
        output_tokens = getattr(usage, "output_tokens", None) if usage is not None else None
        reasoning_tokens = None
        if usage is not None:
            details = getattr(usage, "output_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None) if details is not None else None
        english_query = _clean(parsed.get("english_query"))
        visual_query = _clean(parsed.get("visual_query")) or english_query
        if not english_query:
            raise RuntimeError("OpenAI returned an empty english_query")

        if self.config.translation_cache_enabled:
            self._translation_cache[key] = {
                "english_query": english_query,
                "visual_query": visual_query,
            }
            self._save_translation_cache()

        return english_query, visual_query, {
            "input_language": "vi",
            "translation_provider": "openai",
            "translation_model": str(self.config.translation_model),
            "anchor_query": english_query,
            "visual_query": visual_query,
            "api_translation_used": True,
            "translation_cache_hit": False,
            "translation_error": None,
            "translation_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
            },
        }

    def _build_vi_branches(self, query_vi: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        english_query, visual_query, info = self._translate_vi_once(query_vi)
        branches = [
            {
                "name": "openai_anchor",
                "query": english_query,
                "weight": float(self.config.translation_anchor_weight),
                "kind": "anchor",
            }
        ]
        if visual_query.casefold() != english_query.casefold():
            branches.append(
                {
                    "name": "openai_visual",
                    "query": visual_query,
                    "weight": float(self.config.translation_visual_weight),
                    "kind": "auxiliary",
                }
            )
        return branches, info

    def _build_branches(
        self,
        query_original: str,
        *,
        allow_api_translation: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
        # FAST mode must remain genuinely local/instant. SigLIP2 is multilingual,
        # so a Vietnamese FAST query bypasses the network translation call and
        # searches the literal Vietnamese text directly. AUTO/DUAL/PE keep the
        # cached translation+visual rewrite path for maximum retrieval quality.
        if (
            self.config.use_vietnamese_api_translation
            and looks_vietnamese(query_original)
            and not allow_api_translation
        ):
            branches = [
                {
                    "name": "vi_original_fast",
                    "query": query_original,
                    "weight": 1.0,
                    "kind": "anchor",
                }
            ]
            info = {
                "input_language": "vi",
                "translation_provider": "siglip_multilingual_fast_path",
                "anchor_query": query_original,
                "visual_query": None,
                "api_translation_used": False,
                "translation_cache_hit": False,
                "translation_model": None,
                "translation_error": None,
            }
            return branches, info, 0.0

        if self.config.use_vietnamese_api_translation and looks_vietnamese(query_original):
            started = time.perf_counter()
            try:
                branches, info = self._build_vi_branches(query_original)
                return branches, info, time.perf_counter() - started
            except Exception as exc:
                elapsed = time.perf_counter() - started
                if not self.config.translation_fallback_to_shared:
                    raise
                # Competition fail-open path: do not trigger the shared local
                # translator here. That fallback may lazily load a large MT
                # model after an API failure and turn a transient network issue
                # into a severe live-query latency spike. SigLIP2 is multilingual,
                # so keep the original Vietnamese query as a literal anchor.
                print("[KIS] WARNING: VI->EN API failed; using direct multilingual SigLIP fallback.")
                print("[KIS] Reason:", exc)
                branches = [
                    {
                        "name": "vi_original_fallback",
                        "query": query_original,
                        "weight": 1.0,
                        "kind": "anchor",
                    }
                ]
                info = {
                    "input_language": "vi",
                    "translation_provider": "siglip_multilingual_fallback",
                    "anchor_query": query_original,
                    "visual_query": None,
                    "api_translation_used": False,
                    "translation_cache_hit": False,
                    "translation_model": str(self.config.translation_model),
                    "translation_error": str(exc),
                }
                return branches, info, elapsed

        branches, info, _ = self.query.build_branches(query_original)
        info = dict(info)
        info.setdefault("api_translation_used", False)
        info.setdefault("translation_cache_hit", False)
        info.setdefault("translation_model", None)
        info.setdefault("translation_error", None)
        return branches, info, 0.0

    # ------------------------------------------------------------------
    # Ranking helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _dedupe_by_index(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[Any, ...]] = set()
        output: list[dict[str, Any]] = []
        for item in results:
            if item.get("index") is not None:
                key = ("index", int(item["index"]))
            else:
                key = ("frame", str(item.get("video_id", "")), str(item.get("keyframe_id", "")))
            if key in seen:
                continue
            seen.add(key)
            output.append(item)
        return output

    @staticmethod
    def _rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output = []
        for rank, row in enumerate(rows, start=1):
            item = dict(row)
            item["rank"] = rank
            item.setdefault("score", float(item.get("fusion_score", item.get("cosine_score", 0.0))))
            output.append(item)
        return output

    @staticmethod
    def _video_summary(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for item in results:
            video_id = str(item.get("video_id", ""))
            if not video_id:
                continue
            group = grouped.setdefault(
                video_id,
                {
                    "video_id": video_id,
                    "best_rank": int(item.get("rank", 10**9)),
                    "best_score": float(item.get("score", 0.0)),
                    "best_keyframe_id": item.get("keyframe_id"),
                    "best_frame_id": item.get("frame_id"),
                    "frames": [],
                },
            )
            group["frames"].append(
                {
                    "rank": int(item.get("rank", 10**9)),
                    "keyframe_id": item.get("keyframe_id"),
                    "frame_id": item.get("frame_id"),
                    "timestamp_seconds": item.get("timestamp_seconds"),
                    "score": float(item.get("score", 0.0)),
                    "index": item.get("index"),
                    "keyframe_path": item.get("keyframe_path"),
                }
            )
        output = list(grouped.values())
        for item in output:
            item["frames"] = sorted(item["frames"], key=lambda x: x["rank"])[:5]
        output.sort(key=lambda x: (x["best_rank"], -x["best_score"]))
        for rank, item in enumerate(output, start=1):
            item["video_rank"] = rank
        return output

    def _optional_branches(
        self,
        query_original: str,
        anchor_query: str,
        base_results: list[dict[str, Any]],
        *,
        search_mode: str = "auto",
    ) -> tuple[list[tuple[str, list[dict[str, Any]], float]], dict[str, Any], dict[str, float]]:
        auxiliary: list[tuple[str, list[dict[str, Any]], float]] = []
        diagnostics: dict[str, Any] = {}
        timings: dict[str, float] = {}
        # Route on BOTH original and retrieval-language text. Original text is
        # essential for Vietnamese OCR queries because VI->EN translation may
        # translate the literal on-screen phrase itself.
        route = route_query(f"{query_original} {anchor_query}")
        diagnostics["query_route"] = route.to_dict()
        mode = str(search_mode or "auto").strip().lower()
        run_sparse = mode not in {"fast", "siglip", "pe"}
        run_pe = mode in {"auto", "dual"}
        diagnostics["search_mode"] = mode

        # Temporal KIS -------------------------------------------------
        # Only high-confidence multi-stage descriptions reach this branch.
        # It reuses exact SigLIP scores and local DANTE verification; no new
        # model/index or remote call is introduced.
        started = time.perf_counter()
        temporal_status: dict[str, Any] = {"enabled": bool(self.temporal_kis is not None), "routed": False}
        if run_sparse and self.temporal_kis is not None:
            try:
                plan = choose_scoring_plan(
                    query_original,
                    anchor_query,
                    max_stages=self.config.temporal_kis_max_stages,
                )
                temporal_status["plan"] = plan.to_dict()
                if plan.is_temporal and plan.confidence >= float(self.config.temporal_kis_min_confidence):
                    rows, temporal_diag = self.temporal_kis.search(
                        plan,
                        base_results,
                        stage_top_k=self.config.temporal_kis_stage_top_k,
                        candidate_video_k=self.config.temporal_kis_candidate_video_k,
                        global_rescue_videos=self.config.temporal_kis_global_rescue_videos,
                        frames_per_video=self.config.temporal_kis_frames_per_video,
                        dante_candidate_top_k=self.config.temporal_kis_dante_candidate_top_k,
                        dante_nms_radius=self.config.temporal_kis_dante_nms_radius,
                    )
                    temporal_status.update(temporal_diag)
                    if rows:
                        auxiliary.append(("temporal_kis", rows, self.config.temporal_kis_branch_weight))
            except Exception as exc:
                temporal_status["error"] = str(exc)
        diagnostics["temporal_kis"] = temporal_status
        timings["temporal_kis"] = time.perf_counter() - started

        # Object branch -------------------------------------------------
        started = time.perf_counter()
        constraints = []
        if run_sparse and self.objects is not None and self.objects.ready:
            try:
                object_rows, constraints = self.objects.search(
                    anchor_query,
                    top_k=self.config.object_top_k,
                )
                if object_rows:
                    auxiliary.append(("object", object_rows, self.config.object_branch_weight))
            except Exception as exc:
                diagnostics["object_error"] = str(exc)
        diagnostics["object_constraints"] = [item.to_dict() for item in constraints]
        timings["object"] = time.perf_counter() - started

        # OCR / ASR / captions -----------------------------------------
        started = time.perf_counter()
        text_status: dict[str, Any] = {
            "ready": bool(self.text_index is not None and self.text_index.ready),
            "modalities": sorted(self.text_index.modalities) if self.text_index is not None else [],
            "schema_version": int(getattr(self.text_index, "schema_version", 0)) if self.text_index is not None else 0,
        }
        if run_sparse and self.text_index is not None and self.text_index.ready:
            try:
                if route.ocr and self.text_index.has("ocr"):
                    # OCR must search the literal visible text from the ORIGINAL
                    # query, not a translated wrapper. Example: Vietnamese
                    # ``ĐẠO DIỄN: HOÀN PHÚC`` must not become only ``DIRECTOR:
                    # HOAN PHUC`` before lookup.
                    ocr_query = extract_ocr_search_text(query_original, anchor_query)
                    diagnostics["ocr_search_text"] = ocr_query
                    rows = self.text_index.search_ocr(
                        ocr_query, top_k=self.config.text_branch_top_k
                    )
                    if rows:
                        # Literal exact matches and high-confidence adaptive
                        # co-occurrence matches are both allowed to rescue the
                        # visual ranking. The latter is query-general: it is
                        # derived from OCR evidence, not hard-coded role/brand
                        # words.
                        exact_rows = [
                            row for row in rows
                            if bool(row.get("text_match_exact"))
                            or bool(row.get("text_match_high_confidence"))
                        ][: max(1, int(self.config.ocr_exact_top_k))]
                        strong_rows = [
                            row for row in rows
                            if row not in exact_rows
                            and bool(row.get("text_match_strong"))
                        ][: max(1, int(self.config.ocr_exact_top_k))]
                        weak_rows = [row for row in rows if row not in exact_rows and row not in strong_rows]
                        if exact_rows:
                            auxiliary.append(("ocr_exact", exact_rows, self.config.ocr_exact_branch_weight))
                        if strong_rows:
                            auxiliary.append(("ocr_strong", strong_rows, self.config.ocr_strong_branch_weight))
                        if weak_rows:
                            auxiliary.append(("ocr", weak_rows, self.config.ocr_branch_weight))
                        diagnostics["ocr_match"] = {
                            "exact": len(exact_rows),
                            "strong": len(strong_rows),
                            "weak": len(weak_rows),
                            "top_evidence": rows[0].get("text_evidence"),
                        }
                if route.speech and self.text_index.has("asr"):
                    rows = self.text_index.search(
                        anchor_query, ["asr"], top_k=self.config.text_branch_top_k
                    )
                    if rows:
                        auxiliary.append(("asr", rows, self.config.asr_branch_weight))
                if (
                    self.text_index.has("caption")
                    and (self.config.caption_always_on or route.long_query)
                ):
                    rows = self.text_index.search(
                        anchor_query, ["caption"], top_k=self.config.text_branch_top_k
                    )
                    if rows:
                        auxiliary.append(("caption", rows, self.config.caption_branch_weight))
            except Exception as exc:
                text_status["error"] = str(exc)
        diagnostics["text_index"] = text_status
        timings["text_index"] = time.perf_counter() - started

        # PE-Core -------------------------------------------------------
        started = time.perf_counter()
        pe_status = {
            "enabled": self.config.use_pe_core,
            "ready": bool(self.pe is not None and self.pe.ready),
            "error": None if self.pe is None else self.pe.error,
        }
        if run_pe and self.pe is not None and self.pe.ready:
            try:
                rows = self.pe.search(anchor_query, top_k=self.config.pe_top_k)
                if rows:
                    auxiliary.append(("pe_core", rows, self.config.pe_branch_weight))
            except Exception as exc:
                pe_status["runtime_error"] = str(exc)
        diagnostics["pe_core"] = pe_status
        timings["pe_core"] = time.perf_counter() - started

        # Neighbor refinement -----------------------------------------
        started = time.perf_counter()
        if self.neighbor_refiner is not None:
            try:
                rows = self.neighbor_refiner.search(
                    anchor_query,
                    base_results,
                    top_videos=self.config.neighbor_top_videos,
                    radius=self.config.neighbor_radius,
                )
                if rows:
                    auxiliary.append(("neighbor", rows, self.config.neighbor_branch_weight))
            except Exception as exc:
                diagnostics["neighbor_error"] = str(exc)
        timings["neighbor_refine"] = time.perf_counter() - started

        diagnostics["active_auxiliary_branches"] = [name for name, _, _ in auxiliary]
        return auxiliary, diagnostics, timings

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------
    def search(
        self,
        query_original: str,
        *,
        top_k: int | None = None,
        result_source: str | None = None,
        search_mode: str | None = None,
        include_debug_rankings: bool = True,
        use_result_cache: bool = True,
    ) -> dict[str, Any]:
        query_original = _clean(query_original)
        if not query_original:
            raise ValueError("query_original must not be empty")

        source = (result_source or self.config.default_result_source).strip().lower()
        if source not in {"anchor", "fusion"}:
            raise ValueError("result_source must be 'anchor' or 'fusion'")
        mode = str(search_mode or self.config.default_search_mode).strip().lower()
        if mode == "siglip":
            mode = "fast"
        if mode not in {"fast", "auto", "dual", "pe"}:
            raise ValueError("search_mode must be: fast, auto, dual, or pe")
        requested_top_k = max(1, int(top_k or self.config.final_top_k))
        candidate_pool = max(requested_top_k, int(self.config.candidate_pool))
        cache_key = (query_original, source, mode, requested_top_k, bool(include_debug_rankings))
        # Cache only the compact live-UI payload. Debug/evaluator payloads can
        # contain several 2k-row ranked lists and would waste hundreds of MiB
        # if retained across many benchmark queries.
        cache_enabled = bool(use_result_cache) and (not include_debug_rankings) and requested_top_k <= 100
        cache_started = time.perf_counter()
        cached = self._result_cache_get(cache_key) if cache_enabled else None
        if cached is not None:
            elapsed = time.perf_counter() - cache_started
            diagnostics = cached.setdefault("diagnostics", {})
            diagnostics["result_cache_hit"] = True
            diagnostics["result_cache_entries"] = len(self._result_cache)
            cached["cached_original_timing_seconds"] = cached.get("timing_seconds") or {}
            cached["timing_seconds"] = {"result_cache": elapsed, "total": elapsed}
            return cached

        total_start = time.perf_counter()

        build_start = time.perf_counter()
        branches, build_info, translation_time = self._build_branches(
            query_original,
            allow_api_translation=(mode != "fast"),
        )
        query_build_time = time.perf_counter() - build_start
        anchor_branch = next((branch for branch in branches if branch.get("kind") == "anchor"), branches[0])
        anchor_query = str(anchor_branch["query"])

        # Manual PE rescue bypasses the SigLIP corpus scan completely. It is a
        # useful competition tactic when a semantic concept is described poorly
        # by the primary backbone. Query translation/caching still applies.
        if mode == "pe":
            pe_started = time.perf_counter()
            if self.pe is None or not self.pe.ready:
                raise RuntimeError("PE-Core mode requested but prepared PE index is unavailable")
            pe_rows = self.pe.search(anchor_query, top_k=max(candidate_pool, requested_top_k))
            pe_time = time.perf_counter() - pe_started
            ranked = []
            for rank, row in enumerate(pe_rows[:candidate_pool], start=1):
                item = dict(row)
                score = float(item.get("pe_score", item.get("cosine_score", 0.0)))
                item.update(rank=rank, score=score, result_source="pe", fusion_modalities=["pe_core"])
                ranked.append(item)
            if self.config.max_frames_per_video is None:
                final_results = self._rank_rows(ranked[:requested_top_k])
            else:
                helper = []
                for item in ranked:
                    x = dict(item)
                    x.setdefault("fusion_score", float(x.get("score", 0.0)))
                    helper.append(x)
                final_results = select_diverse_results(helper, requested_top_k, self.config.max_frames_per_video)
            final_results = self.mapping.enrich_many(final_results)
            total_time = time.perf_counter() - total_start
            diagnostics = {
                "search_mode": "pe",
                "pe_core": self.pe.status(),
                "active_auxiliary_branches": ["pe_core"],
                "frame_mapping": {
                    "mapping_dir_exists": self.mapping.mapping_dir.exists(),
                    "mapped_final": sum(bool(row.get("frame_mapping_valid")) for row in final_results),
                    "final_count": len(final_results),
                },
                "latency_warning": total_time > float(self.config.warning_total_seconds),
            }
            timing = {
                "translation_rewrite": translation_time,
                "query_build": query_build_time,
                "pe_core": pe_time,
                "diversity_and_mapping": max(0.0, total_time - pe_time - query_build_time),
                "total": total_time,
            }
            result_payload = {
                "task": "textual_kis",
                "query_original": query_original,
                **build_info,
                "branches": branches,
                "query_route": {},
                "result_source": "pe",
                "search_mode": "pe",
                "results": final_results,
                "video_candidates": self._video_summary(final_results),
                "anchor_results": ranked if include_debug_rankings else [],
                "fusion_results": ranked if include_debug_rankings else [],
                "semantic_fusion_results": ranked if include_debug_rankings else [],
                "diagnostics": diagnostics,
                "timing_seconds": timing,
                "config": asdict(self.config),
            }
            result_payload["diagnostics"]["result_cache_hit"] = False
            if cache_enabled:
                self._result_cache_put(cache_key, result_payload)
            return result_payload

        search_start = time.perf_counter()
        results_by_branch = self.siglip.search_branches(
            branches,
            max(int(self.config.branch_top_k), candidate_pool),
        )
        siglip_time = time.perf_counter() - search_start

        fusion_start = time.perf_counter()
        base_fused = anchor_safe_fusion(branches, results_by_branch, self.retrieval_config)
        base_fused = self._dedupe_by_index(base_fused)[:candidate_pool]
        semantic_fusion_ranked = add_display_fields(base_fused)

        anchor_raw = results_by_branch.get(anchor_branch["name"], [])[:candidate_pool]
        anchor_ranked: list[dict[str, Any]] = []
        for rank, row in enumerate(anchor_raw, start=1):
            item = dict(row)
            score = float(item.get("cosine_score", 0.0))
            item.update(rank=rank, score=score, semantic_score=score, result_source="anchor")
            anchor_ranked.append(item)
        semantic_fusion_time = time.perf_counter() - fusion_start

        aux_branches, diagnostics, aux_timings = self._optional_branches(
            query_original,
            anchor_query,
            semantic_fusion_ranked,
            search_mode=mode,
        )

        multi_start = time.perf_counter()
        if aux_branches:
            effective_aux = aux_branches
            if self.config.use_adaptive_fusion:
                effective_aux, adaptive_diag = query_adaptive_auxiliary_weights(
                    semantic_fusion_ranked,
                    aux_branches,
                    query_route=diagnostics.get("query_route") or {},
                    agreement_top_k=self.config.adaptive_fusion_agreement_top_k,
                    max_multiplier=self.config.adaptive_fusion_max_multiplier,
                )
                diagnostics["adaptive_fusion"] = adaptive_diag
            multimodal_ranked = multimodal_rrf(
                semantic_fusion_ranked,
                effective_aux,
                rrf_k=self.config.multimodal_rrf_k,
                agreement_bonus=self.config.multimodal_agreement_bonus,
            )[:candidate_pool]
        else:
            multimodal_ranked = [dict(item) for item in semantic_fusion_ranked[:candidate_pool]]
            for rank, item in enumerate(multimodal_ranked, start=1):
                item["rank"] = rank
        multimodal_time = time.perf_counter() - multi_start

        selected_pool = anchor_ranked if source == "anchor" else multimodal_ranked
        if source == "fusion":
            for item in selected_pool:
                item.setdefault("result_source", "fusion")

        output_start = time.perf_counter()
        if self.config.max_frames_per_video is None:
            final_results = self._rank_rows(selected_pool[:requested_top_k])
        else:
            helper_rows = []
            for item in selected_pool:
                row = dict(item)
                row.setdefault("fusion_score", float(row.get("score", 0.0)))
                helper_rows.append(row)
            final_results = select_diverse_results(
                helper_rows,
                requested_top_k,
                self.config.max_frames_per_video,
            )

        # The official frame mapping is attached after ranking and never changes
        # score/order. This keeps retrieval and submission identity separate.
        final_results = self.mapping.enrich_many(final_results)
        # UI hot path only needs final results. Evaluators can request deep
        # mapped rankings explicitly; avoiding ~3*candidate_pool enrichment
        # calls removes substantial Python/disk overhead from live queries.
        if include_debug_rankings:
            anchor_ranked = self.mapping.enrich_many(anchor_ranked[:candidate_pool])
            semantic_fusion_ranked = self.mapping.enrich_many(semantic_fusion_ranked[:candidate_pool])
            multimodal_ranked = self.mapping.enrich_many(multimodal_ranked[:candidate_pool])
        output_time = time.perf_counter() - output_start

        total_time = time.perf_counter() - total_start
        timing = {
            "translation_rewrite": translation_time,
            "query_build": query_build_time,
            "siglip_search": siglip_time,
            "semantic_fusion": semantic_fusion_time,
            **aux_timings,
            "multimodal_fusion": multimodal_time,
            "diversity_and_mapping": output_time,
            "total": total_time,
        }

        diagnostics["frame_mapping"] = {
            "mapping_dir_exists": self.mapping.mapping_dir.exists(),
            "mapped_final": sum(bool(row.get("frame_mapping_valid")) for row in final_results),
            "final_count": len(final_results),
        }
        diagnostics["latency_warning"] = total_time > float(self.config.warning_total_seconds)

        result_payload = {
            "task": "textual_kis",
            "query_original": query_original,
            **build_info,
            "branches": branches,
            "query_route": diagnostics.get("query_route", {}),
            "result_source": source,
            "search_mode": mode,
            "results": final_results,
            "video_candidates": self._video_summary(final_results),
            "anchor_results": anchor_ranked if include_debug_rankings else [],
            # Keep the public fusion_results name as the actual final candidate
            # ranking so existing evaluators automatically assess the new stack.
            "fusion_results": multimodal_ranked if include_debug_rankings else [],
            "semantic_fusion_results": semantic_fusion_ranked if include_debug_rankings else [],
            "diagnostics": diagnostics,
            "timing_seconds": timing,
            "config": asdict(self.config),
        }
        result_payload["diagnostics"]["result_cache_hit"] = False
        if cache_enabled:
            self._result_cache_put(cache_key, result_payload)
        return result_payload

    def search_similar(
        self,
        video_id: str,
        keyframe_id: str,
        *,
        top_k: int = 100,
        mode: str = "dual",
    ) -> dict[str, Any]:
        """Fast image-as-example retrieval from an already indexed keyframe."""
        mode = str(mode or "dual").strip().lower()
        if mode not in {"siglip", "fast", "dual", "pe"}:
            raise ValueError("similarity mode must be siglip, dual, or pe")
        row_index = self.mapping.metadata_index(video_id, keyframe_id)
        if row_index is None:
            raise KeyError(f"Unknown canonical keyframe: {video_id}/{keyframe_id}")
        started = time.perf_counter()
        branches: list[tuple[str, list[dict[str, Any]], float]] = []
        if mode in {"siglip", "fast", "dual"}:
            rows = self.siglip.search_by_index(row_index, max(top_k * 5, top_k), exclude_self=True)
            branches.append(("siglip_image", rows, 1.0))
        if mode in {"dual", "pe"}:
            if self.pe is None or not self.pe.ready:
                if mode == "pe":
                    raise RuntimeError("PE-Core similarity requested but PE index is unavailable")
            else:
                rows = self.pe.search_by_index(row_index, top_k=max(top_k * 5, top_k), exclude_self=True)
                branches.append(("pe_image", rows, 0.75))
        if not branches:
            raise RuntimeError("No image-similarity backend is available")

        if len(branches) == 1:
            ranked = []
            for rank, row in enumerate(branches[0][1], start=1):
                item = dict(row)
                item.update(rank=rank, score=float(item.get("cosine_score", 0.0)), fusion_modalities=[branches[0][0]])
                ranked.append(item)
        else:
            base = []
            for rank, row in enumerate(branches[0][1], start=1):
                item = dict(row)
                item.update(rank=rank, score=float(item.get("cosine_score", 0.0)))
                base.append(item)
            ranked = multimodal_rrf(
                base,
                [(branches[1][0], branches[1][1], branches[1][2])],
                rrf_k=self.config.multimodal_rrf_k,
                agreement_bonus=self.config.multimodal_agreement_bonus,
            )

        helper = []
        for item in ranked:
            row = dict(item)
            row.setdefault("fusion_score", float(row.get("score", row.get("cosine_score", 0.0))))
            helper.append(row)
        if self.config.max_frames_per_video is None:
            final = self._rank_rows(helper[:top_k])
        else:
            final = select_diverse_results(helper, int(top_k), self.config.max_frames_per_video)
        final = self.mapping.enrich_many(final)
        return {
            "task": "image_similarity",
            "query_original": f"SIMILAR {video_id}/{keyframe_id}",
            "anchor_query": None,
            "visual_query": None,
            "search_mode": mode,
            "result_source": "similarity",
            "results": final,
            "video_candidates": self._video_summary(final),
            "diagnostics": {
                "source": {"video_id": video_id, "keyframe_id": keyframe_id, "index": row_index},
                "active_auxiliary_branches": [x[0] for x in branches],
            },
            "timing_seconds": {"total": time.perf_counter() - started},
            "config": asdict(self.config),
        }

    def status(self) -> dict[str, Any]:
        return {
            "profile": self.config.profile,
            "siglip": self.siglip.status(),
            "text_index": {
                "ready": bool(self.text_index is not None and self.text_index.ready),
                "schema_version": int(getattr(self.text_index, "schema_version", 0)) if self.text_index else 0,
                "modalities": sorted(self.text_index.modalities) if self.text_index else [],
            },
            "pe_core": None if self.pe is None else self.pe.status(),
            "temporal_kis": {
                "enabled": bool(self.temporal_kis is not None),
                "min_confidence": float(self.config.temporal_kis_min_confidence),
                "stage_top_k": int(self.config.temporal_kis_stage_top_k),
            },
            "object": {
                "ready": bool(self.objects is not None and self.objects.ready),
                "postings_ready": bool(getattr(self.objects, "postings_ready", False)) if self.objects else False,
            },
            "result_cache_entries": len(self._result_cache),
        }

    def print_summary(self, payload: dict[str, Any], preview: int | None = None) -> None:
        preview = int(preview or self.config.preview_k)
        print("\n=== KIS QUERY ===")
        print("Input :", payload["query_original"])
        anchor_query = payload.get("anchor_query")
        if anchor_query and anchor_query != payload["query_original"]:
            print("EN    :", anchor_query)
        if payload.get("visual_query"):
            print("Visual:", payload["visual_query"])
        if payload.get("translation_provider"):
            print(
                "Translation:", payload.get("translation_provider"),
                "| model=", payload.get("translation_model"),
            )
            usage = payload.get("translation_usage") or {}
            if any(value is not None for value in usage.values()):
                print(
                    "API tokens:",
                    f"in={usage.get('input_tokens')} out={usage.get('output_tokens')} "
                    f"reasoning={usage.get('reasoning_tokens')}",
                )

        print("\nBranches:")
        for branch in payload["branches"]:
            print(
                f"  - {branch['name']} ({branch['kind']}, "
                f"w={float(branch['weight']):.2f}): {branch['query']}"
            )
        active = payload.get("diagnostics", {}).get("active_auxiliary_branches", [])
        print("Auxiliary:", ", ".join(active) if active else "none")
        constraints = payload.get("diagnostics", {}).get("object_constraints", [])
        if constraints:
            print("Objects:", ", ".join(item["label"] for item in constraints))

        print(f"\n=== KIS TOP-{min(preview, len(payload['results']))} ===")
        for item in payload["results"][:preview]:
            frame_id = item.get("frame_id")
            frame_text = "?" if frame_id is None else str(frame_id)
            print(
                f"{int(item['rank']):03d}. {item.get('video_id')} | "
                f"KF={item.get('keyframe_id')} | frame={frame_text} | "
                f"score={float(item.get('score', 0.0)):.6f}"
            )

        print("\nTiming:")
        for key, value in payload["timing_seconds"].items():
            print(f"  {key:22s}: {float(value):.3f}s")
        if payload.get("diagnostics", {}).get("latency_warning"):
            print("[KIS] WARNING: total latency exceeded configured live target.")
