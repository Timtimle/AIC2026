from __future__ import annotations

import html
import json
import re
from typing import Any

import requests
import torch

from .config import RetrievalConfig


VIETNAMESE_CHARACTERS = set(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩị"
    "óòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊ"
    "ÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)

VIETNAMESE_WORDS = {
    "một", "người", "đang", "trong", "trên", "dưới", "mặc", "màu",
    "nam", "nữ", "và", "có", "với", "tại", "giơ", "đứng", "ngồi",
    "chạy", "sau", "trước", "cầm", "nhìn", "bên", "phía",
}


def looks_vietnamese(text: str) -> bool:
    if any(ch in VIETNAMESE_CHARACTERS for ch in text):
        return True
    words = set(re.findall(r"\b[\wÀ-ỹ]+\b", text.lower(), flags=re.UNICODE))
    return len(words & VIETNAMESE_WORDS) >= 2


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _normalize_object_constraints(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    output: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, dict):
            continue
        label = " ".join(str(raw.get("label", "")).strip().split())
        if not label:
            continue

        mode = str(raw.get("count_mode", "presence")).strip().lower()
        if mode not in {"presence", "exact", "min", "max"}:
            mode = "presence"

        count_raw = raw.get("count")
        count = None
        if count_raw is not None:
            try:
                count = int(count_raw)
                if count < 0:
                    count = None
            except (TypeError, ValueError):
                count = None

        if count is None:
            mode = "presence"

        output.append({"label": label, "count": count, "count_mode": mode})

    dedup: dict[tuple[str, int | None, str], dict[str, Any]] = {}
    for item in output:
        key = (item["label"].casefold(), item["count"], item["count_mode"])
        dedup[key] = item
    return list(dedup.values())


class QueryProcessor:
    """Translate Vietnamese queries and create safe English retrieval branches."""

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self._nllb_tokenizer = None
        self._nllb_model = None
        self._qwen_tokenizer = None
        self._qwen_model = None
        self._qwen_device: str | None = None

    def _translate_google_cloud(self, text: str) -> str:
        if not self.config.google_translate_api_key:
            raise RuntimeError("GOOGLE_TRANSLATE_API_KEY is not set")

        response = requests.post(
            self.config.google_translate_endpoint,
            params={"key": self.config.google_translate_api_key},
            json={
                "q": text,
                "source": "vi",
                "target": "en",
                "format": "text",
                "model": "nmt",
            },
            timeout=self.config.google_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        translated = payload["data"]["translations"][0]["translatedText"]
        return html.unescape(translated).strip()

    def _translate_google_web_fallback(self, text: str) -> str:
        if not self.config.allow_deep_translator_fallback:
            raise RuntimeError("deep-translator fallback disabled")
        try:
            from deep_translator import GoogleTranslator
        except ImportError as exc:
            raise RuntimeError(
                "deep-translator is not installed. Run: pip install deep-translator"
            ) from exc

        translated = GoogleTranslator(source="vi", target="en").translate(text)
        if not translated:
            raise RuntimeError("Google web fallback returned empty text")
        return str(translated).strip()

    def _load_nllb(self) -> None:
        if self._nllb_tokenizer is not None and self._nllb_model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        print("Loading emergency NLLB fallback...")
        self._nllb_tokenizer = AutoTokenizer.from_pretrained(
            self.config.nllb_model_id,
            src_lang="vie_Latn",
        )
        self._nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.nllb_model_id
        ).to("cpu").eval()

    def _translate_nllb_fallback(self, text: str) -> str:
        if not self.config.allow_nllb_fallback:
            raise RuntimeError("NLLB fallback disabled")
        self._load_nllb()
        assert self._nllb_tokenizer is not None
        assert self._nllb_model is not None

        encoded = self._nllb_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        english_id = self._nllb_tokenizer.convert_tokens_to_ids("eng_Latn")
        with torch.inference_mode():
            ids = self._nllb_model.generate(
                **encoded,
                forced_bos_token_id=english_id,
                max_new_tokens=128,
                num_beams=4,
                early_stopping=True,
            )
        return self._nllb_tokenizer.batch_decode(
            ids, skip_special_tokens=True
        )[0].strip()

    def translate_vi_to_en(self, text: str) -> tuple[str, str]:
        errors: list[str] = []

        if self.config.google_translate_api_key:
            try:
                return self._translate_google_cloud(text), "google_cloud_nmt"
            except Exception as exc:
                errors.append(f"Google Cloud: {exc}")

        if self.config.allow_deep_translator_fallback:
            try:
                return self._translate_google_web_fallback(text), "google_web_fallback"
            except Exception as exc:
                errors.append(f"Google web: {exc}")

        if self.config.allow_nllb_fallback:
            try:
                return self._translate_nllb_fallback(text), "nllb_fallback"
            except Exception as exc:
                errors.append(f"NLLB: {exc}")

        raise RuntimeError("All translation providers failed:\n- " + "\n- ".join(errors))

    def _load_qwen_rewriter(self) -> None:
        if self._qwen_tokenizer is not None and self._qwen_model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._qwen_device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._qwen_device == "cuda" else torch.float32

        print(
            f"Loading query rewriter: {self.config.qwen_query_model} "
            f"on {self._qwen_device}..."
        )
        self._qwen_tokenizer = AutoTokenizer.from_pretrained(
            self.config.qwen_query_model
        )
        self._qwen_model = AutoModelForCausalLM.from_pretrained(
            self.config.qwen_query_model,
            torch_dtype=dtype,
        ).to(self._qwen_device).eval()
        print("Qwen query rewriter ready")

    def _qwen_analyze_english(
        self,
        anchor_english: str,
    ) -> tuple[list[tuple[str, str, float]], list[dict[str, Any]]]:
        if not self.config.enable_qwen_expansion:
            return [], []

        self._load_qwen_rewriter()
        assert self._qwen_tokenizer is not None
        assert self._qwen_model is not None
        assert self._qwen_device is not None

        system_prompt = (
            "Analyze an English description for image retrieval. Do not translate and "
            "do not add facts. Preserve every explicitly stated person count, gender, "
            "color, clothing, object, action, body pose, spatial relation, text and "
            "scene. Return JSON only with exactly three keys: visual, focus, objects. "
            "visual = one natural full visual sentence. focus = a concise retrieval "
            "query retaining the most discriminative visible facts. objects = a JSON "
            "array of detector-style visible object constraints. Each object item has "
            "label, count, count_mode. label must be a generic physical object/category "
            "such as Person, Car, Bottle, Chair, Table, Mobile phone, etc.; never put "
            "color, gender, clothing, actions, scene names or spatial relations in the "
            "label. count is an integer only when the source explicitly specifies a "
            "numeric quantity; otherwise null. count_mode is exact for exact quantities, "
            "min for 'at least', max for 'at most', otherwise presence. Do not infer "
            "unstated counts or objects."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"SOURCE ENGLISH:\n{anchor_english}"},
        ]

        try:
            prompt_text = self._qwen_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self._qwen_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self._qwen_tokenizer(
            [prompt_text],
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self._qwen_device)

        with torch.inference_mode():
            generated = self._qwen_model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False,
                use_cache=True,
            )

        new_tokens = generated[0, inputs["input_ids"].shape[1] :]
        decoded = self._qwen_tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()
        parsed = _extract_json_object(decoded)
        if not parsed:
            print("WARNING: Qwen analysis JSON parse failed; using anchor only.")
            print("Qwen raw output:", decoded)
            return [], []

        branches: list[tuple[str, str, float]] = []
        visual = " ".join(str(parsed.get("visual", "")).strip().split())
        focus = " ".join(str(parsed.get("focus", "")).strip().split())
        constraints = _normalize_object_constraints(parsed.get("objects", []))

        seen = {anchor_english.casefold().strip()}
        if visual and visual.casefold() not in seen:
            branches.append(("qwen_visual", visual, self.config.qwen_visual_weight))
            seen.add(visual.casefold())
        if focus and focus.casefold() not in seen:
            branches.append(("qwen_focus", focus, self.config.qwen_focus_weight))
        return branches, constraints

    def build_branches(
        self,
        query_original: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        if looks_vietnamese(query_original):
            translated, provider = self.translate_vi_to_en(query_original)
            anchor = " ".join(translated.split())
            anchor_name = "google_anchor"
            input_language = "vi"
        else:
            anchor = " ".join(query_original.strip().split())
            provider = None
            anchor_name = "english_original"
            input_language = "en"

        branches: list[dict[str, Any]] = [
            {
                "name": anchor_name,
                "query": anchor,
                "weight": self.config.google_branch_weight,
                "kind": "anchor",
            }
        ]

        constraints: list[dict[str, Any]] = []
        qwen_error = None
        if self.config.enable_qwen_expansion:
            try:
                expansions, constraints = self._qwen_analyze_english(anchor)
                for name, query, weight in expansions:
                    branches.append(
                        {
                            "name": name,
                            "query": query,
                            "weight": weight,
                            "kind": "auxiliary",
                        }
                    )
            except Exception as exc:
                qwen_error = str(exc)
                print("WARNING: Qwen analysis failed; continuing with anchor only.")
                print("Reason:", exc)

        info = {
            "input_language": input_language,
            "translation_provider": provider,
            "anchor_query": anchor,
            "qwen_model": (
                self.config.qwen_query_model
                if self.config.enable_qwen_expansion
                else None
            ),
            "qwen_error": qwen_error,
        }
        return branches, info, constraints
