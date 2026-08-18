import gc
import html
import json
import os
import re
import sys
import time
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import requests
import torch
from PIL import Image, ImageDraw, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


SCRIPT_VERSION = "siglip2-google-qwen-object-aware-v5-2026-08-10"
print(f"[search_siglip2] VERSION: {SCRIPT_VERSION}")
print(f"[search_siglip2] FILE: {Path(__file__).resolve()}")

# =========================================================
# Paths
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX_DIR = DATA / "index_siglip2"
FEATURES_PATH = INDEX_DIR / "features.npy"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OBJECT_INDEX_DIR = DATA / "index_objects"
OBJECT_OFFSETS_PATH = OBJECT_INDEX_DIR / "offsets.npy"
OBJECT_CLASS_IDS_PATH = OBJECT_INDEX_DIR / "class_ids.npy"
OBJECT_SCORES_PATH = OBJECT_INDEX_DIR / "scores.npy"
OBJECT_BOXES_PATH = OBJECT_INDEX_DIR / "boxes.npy"
OBJECT_CLASSES_PATH = OBJECT_INDEX_DIR / "classes.json"


# =========================================================
# Configuration
# =========================================================

SIGLIP_MODEL_ID = "hf-hub:timm/ViT-gopt-16-SigLIP2-384"
SIGLIP_DEVICE = "cpu"

BRANCH_TOP_K = 500
FINAL_TOP_K = 100
CHUNK_SIZE = 8192

# Google translation is the anchor branch. Qwen only expands/rephrases the
# ALREADY translated English query. It never replaces the Google translation.
GOOGLE_BRANCH_WEIGHT = 1.00
QWEN_VISUAL_WEIGHT = 0.45
QWEN_FOCUS_WEIGHT = 0.35
FUSION_AGREEMENT_BONUS = 0.15
RRF_K = 60

# Qwen is deliberately small here: translation quality comes from Google;
# Qwen is only a recall booster. Override with an environment variable if you
# want to benchmark a larger rewriter later.
QWEN_QUERY_MODEL = os.getenv("QWEN_QUERY_MODEL", "Qwen/Qwen3-0.6B")
ENABLE_QWEN_EXPANSION = os.getenv("ENABLE_QWEN_EXPANSION", "1") != "0"

# Official Google Cloud Translation Basic API (recommended for competition).
# Set once in PowerShell:
#   $env:GOOGLE_TRANSLATE_API_KEY="YOUR_KEY"
GOOGLE_TRANSLATE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY", "").strip()
GOOGLE_TRANSLATE_ENDPOINT = (
    "https://translation.googleapis.com/language/translate/v2"
)
GOOGLE_TIMEOUT_SECONDS = 8

# If no Cloud API key exists, the script can use deep-translator for quick
# local testing. This is NOT the preferred competition path because it is an
# unofficial web frontend and can be less reliable than the official API.
ALLOW_DEEP_TRANSLATOR_FALLBACK = True

# NLLB is only an emergency offline fallback. It is NOT fused into normal
# results when Google succeeds, because we already observed that it can distort
# visually important wording.
ALLOW_NLLB_FALLBACK = True
NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"

MAX_FRAMES_PER_VIDEO = 3
SHEET_COLUMNS = 5
THUMB_WIDTH = 250
THUMB_HEIGHT = 150
LABEL_HEIGHT = 62
BRANCH_PREVIEW_K = 10

# Object-aware reranking. The side index is aligned 1:1 with SigLIP metadata.
OBJECT_CANDIDATE_POOL = 1500
OBJECT_QUERY_MIN_SCORE = 0.20
OBJECT_CROSS_CLASS_NMS_IOU = 0.75
OBJECT_CLASS_TOP_K = 5
OBJECT_CLASS_MIN_SIM = 0.20
OBJECT_RERANK_STRENGTH = 0.30
OBJECT_FACTOR_MIN = 0.70
OBJECT_FACTOR_MAX = 1.35


# =========================================================
# Validation + index loading
# =========================================================

if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"SigLIP2 index not found: {FEATURES_PATH}")
if not METADATA_PATH.exists():
    raise FileNotFoundError(f"SigLIP2 metadata not found: {METADATA_PATH}")

print("Loading SigLIP2 index...")
features = np.load(FEATURES_PATH, mmap_mode="r")
with METADATA_PATH.open("r", encoding="utf-8") as file:
    metadata = [json.loads(line) for line in file if line.strip()]

if features.ndim != 2:
    raise RuntimeError(f"Invalid index shape: {features.shape}")
if features.shape[0] != len(metadata):
    raise RuntimeError(
        f"Feature vectors: {features.shape[0]}, metadata rows: {len(metadata)}"
    )

print("Index shape:", features.shape)
print("Metadata rows:", len(metadata))

_object_paths = [
    OBJECT_OFFSETS_PATH,
    OBJECT_CLASS_IDS_PATH,
    OBJECT_SCORES_PATH,
    OBJECT_BOXES_PATH,
    OBJECT_CLASSES_PATH,
]
missing_object_index = [p for p in _object_paths if not p.exists()]
OBJECT_INDEX_READY = not missing_object_index

if OBJECT_INDEX_READY:
    print("\nLoading object side index...")
    object_offsets = np.load(OBJECT_OFFSETS_PATH, mmap_mode="r")
    object_class_ids = np.load(OBJECT_CLASS_IDS_PATH, mmap_mode="r")
    object_scores = np.load(OBJECT_SCORES_PATH, mmap_mode="r")
    object_boxes = np.load(OBJECT_BOXES_PATH, mmap_mode="r")
    object_classes = json.loads(OBJECT_CLASSES_PATH.read_text(encoding="utf-8"))

    if len(object_offsets) != len(metadata) + 1:
        raise RuntimeError(
            f"Object offsets length {len(object_offsets)} != metadata+1 {len(metadata)+1}"
        )
    if not (len(object_class_ids) == len(object_scores) == len(object_boxes)):
        raise RuntimeError("Object index arrays have inconsistent lengths")

    object_entity_names = [str(row["entity"]).strip() for row in object_classes]
    print(
        f"Object index ready: {len(object_classes):,} classes, "
        f"{len(object_class_ids):,} detections, {len(metadata):,} frames"
    )
else:
    object_offsets = object_class_ids = object_scores = object_boxes = None
    object_classes = []
    object_entity_names = []
    print("\nWARNING: object index not found; object reranking is disabled.")
    for path in missing_object_index:
        print("  missing:", path)


# =========================================================
# SigLIP2 text encoder
# =========================================================

print("\nLoading SigLIP2 text encoder...")
siglip_model, _, _ = open_clip.create_model_and_transforms(
    SIGLIP_MODEL_ID,
    device=SIGLIP_DEVICE,
    precision="fp16",
)
siglip_tokenizer = open_clip.get_tokenizer(SIGLIP_MODEL_ID)

# Image tower is unnecessary at query time because image embeddings are cached.
if hasattr(siglip_model, "visual"):
    siglip_model.visual = None

# Text tower on CPU is safer in float32.
siglip_model = siglip_model.float().eval()
gc.collect()
print("SigLIP2 text encoder ready")


# =========================================================
# Language detection
# =========================================================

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


# =========================================================
# Translation providers
# =========================================================

_nllb_tokenizer = None
_nllb_model = None


def translate_google_cloud(text: str) -> str:
    """Official Google Cloud Translation Basic API (v2)."""
    if not GOOGLE_TRANSLATE_API_KEY:
        raise RuntimeError("GOOGLE_TRANSLATE_API_KEY is not set")

    response = requests.post(
        GOOGLE_TRANSLATE_ENDPOINT,
        params={"key": GOOGLE_TRANSLATE_API_KEY},
        json={
            "q": text,
            "source": "vi",
            "target": "en",
            "format": "text",
            "model": "nmt",
        },
        timeout=GOOGLE_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    translated = payload["data"]["translations"][0]["translatedText"]
    return html.unescape(translated).strip()


def translate_google_web_fallback(text: str) -> str:
    """Quick test fallback using deep-translator's Google frontend."""
    if not ALLOW_DEEP_TRANSLATOR_FALLBACK:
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


def load_nllb() -> None:
    global _nllb_tokenizer, _nllb_model
    if _nllb_tokenizer is not None and _nllb_model is not None:
        return

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print("Loading emergency NLLB fallback...")
    _nllb_tokenizer = AutoTokenizer.from_pretrained(
        NLLB_MODEL_ID,
        src_lang="vie_Latn",
    )
    _nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_MODEL_ID
    ).to("cpu").eval()


def translate_nllb_fallback(text: str) -> str:
    if not ALLOW_NLLB_FALLBACK:
        raise RuntimeError("NLLB fallback disabled")

    load_nllb()
    assert _nllb_tokenizer is not None
    assert _nllb_model is not None

    encoded = _nllb_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    english_id = _nllb_tokenizer.convert_tokens_to_ids("eng_Latn")

    with torch.inference_mode():
        ids = _nllb_model.generate(
            **encoded,
            forced_bos_token_id=english_id,
            max_new_tokens=128,
            num_beams=4,
            early_stopping=True,
        )

    return _nllb_tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()


def translate_vi_to_en(text: str) -> tuple[str, str]:
    """Return (translation, provider).

    Priority:
      1) Official Google Cloud Translation
      2) Google web fallback for quick testing
      3) NLLB emergency offline fallback
    """
    errors: list[str] = []

    if GOOGLE_TRANSLATE_API_KEY:
        try:
            return translate_google_cloud(text), "google_cloud_nmt"
        except Exception as exc:
            errors.append(f"Google Cloud: {exc}")

    if ALLOW_DEEP_TRANSLATOR_FALLBACK:
        try:
            return translate_google_web_fallback(text), "google_web_fallback"
        except Exception as exc:
            errors.append(f"Google web: {exc}")

    if ALLOW_NLLB_FALLBACK:
        try:
            return translate_nllb_fallback(text), "nllb_fallback"
        except Exception as exc:
            errors.append(f"NLLB: {exc}")

    raise RuntimeError("All translation providers failed:\n- " + "\n- ".join(errors))


# =========================================================
# Qwen English visual-query expansion (general, no hand rules)
# =========================================================

_qwen_tokenizer = None
_qwen_model = None
_qwen_device = None


def load_qwen_rewriter() -> None:
    global _qwen_tokenizer, _qwen_model, _qwen_device
    if _qwen_tokenizer is not None and _qwen_model is not None:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    _qwen_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if _qwen_device == "cuda" else torch.float32

    print(f"Loading query rewriter: {QWEN_QUERY_MODEL} on {_qwen_device}...")
    _qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_QUERY_MODEL)
    _qwen_model = AutoModelForCausalLM.from_pretrained(
        QWEN_QUERY_MODEL,
        torch_dtype=dtype,
    ).to(_qwen_device).eval()
    print("Qwen query rewriter ready")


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

    # Deduplicate exact repeated labels without inventing any synonym rules.
    dedup: dict[tuple[str, int | None, str], dict[str, Any]] = {}
    for item in output:
        key = (item["label"].casefold(), item["count"], item["count_mode"])
        dedup[key] = item
    return list(dedup.values())


def qwen_analyze_english(
    anchor_english: str,
) -> tuple[list[tuple[str, str, float]], list[dict[str, Any]]]:
    """Create auxiliary retrieval queries and explicit object constraints.

    Qwen receives English only. Object constraints describe visible, detector-like
    entities; attributes such as color, gender, clothing, actions and relations
    remain in the semantic SigLIP query instead of being forced into object labels.
    """
    if not ENABLE_QWEN_EXPANSION:
        return [], []

    load_qwen_rewriter()
    assert _qwen_tokenizer is not None
    assert _qwen_model is not None
    assert _qwen_device is not None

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
    user_prompt = f"SOURCE ENGLISH:\n{anchor_english}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        prompt_text = _qwen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = _qwen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = _qwen_tokenizer(
        [prompt_text],
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(_qwen_device)

    with torch.inference_mode():
        generated = _qwen_model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            use_cache=True,
        )

    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    decoded = _qwen_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    parsed = _extract_json_object(decoded)

    if not parsed:
        print("WARNING: Qwen analysis JSON parse failed; using anchor only.")
        print("Qwen raw output:", decoded)
        return [], []

    branches: list[tuple[str, str, float]] = []
    visual = " ".join(str(parsed.get("visual", "")).strip().split())
    focus = " ".join(str(parsed.get("focus", "")).strip().split())
    constraints = _normalize_object_constraints(parsed.get("objects", []))

    source_key = anchor_english.casefold().strip()
    seen = {source_key}
    if visual and visual.casefold() not in seen:
        branches.append(("qwen_visual", visual, QWEN_VISUAL_WEIGHT))
        seen.add(visual.casefold())
    if focus and focus.casefold() not in seen:
        branches.append(("qwen_focus", focus, QWEN_FOCUS_WEIGHT))

    return branches, constraints


# =========================================================
# Branch building
# =========================================================


def build_english_branches(
    query_original: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Build retrieval branches plus object constraints without case-specific rules."""
    if looks_vietnamese(query_original):
        translated, provider = translate_vi_to_en(query_original)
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
            "weight": GOOGLE_BRANCH_WEIGHT,
            "kind": "anchor",
        }
    ]

    constraints: list[dict[str, Any]] = []
    qwen_error = None
    if ENABLE_QWEN_EXPANSION:
        try:
            expansions, constraints = qwen_analyze_english(anchor)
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
        "qwen_model": QWEN_QUERY_MODEL if ENABLE_QWEN_EXPANSION else None,
        "qwen_error": qwen_error,
    }
    return branches, info, constraints


# =========================================================
# SigLIP2 query encoding
# =========================================================


def encode_texts(queries: list[str]) -> np.ndarray:
    if not queries:
        raise ValueError("queries must not be empty")

    tokens = siglip_tokenizer(queries)
    if isinstance(tokens, dict):
        tokens = {k: v.to(SIGLIP_DEVICE) for k, v in tokens.items()}
    else:
        tokens = tokens.to(SIGLIP_DEVICE)

    with torch.inference_mode():
        if isinstance(tokens, dict):
            try:
                text_features = siglip_model.encode_text(**tokens, normalize=True)
            except TypeError:
                text_features = siglip_model.encode_text(tokens, normalize=True)
        else:
            text_features = siglip_model.encode_text(tokens, normalize=True)

    vectors = text_features.float().cpu().numpy().astype(np.float32)
    if vectors.ndim != 2:
        raise RuntimeError(f"Invalid text embedding shape: {vectors.shape}")
    if vectors.shape[1] != features.shape[1]:
        raise RuntimeError(
            f"Query dim {vectors.shape[1]} != index dim {features.shape[1]}"
        )
    return vectors


# =========================================================
# Object-aware side-index matching and reranking
# =========================================================

_object_class_text_features: np.ndarray | None = None
_object_exact_name_to_ids: dict[str, list[int]] | None = None


def _normalized_object_name(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _prepare_object_class_lookup() -> None:
    global _object_class_text_features, _object_exact_name_to_ids
    if not OBJECT_INDEX_READY:
        return
    if _object_exact_name_to_ids is None:
        lookup: dict[str, list[int]] = {}
        for class_id, entity in enumerate(object_entity_names):
            lookup.setdefault(_normalized_object_name(entity), []).append(class_id)
        _object_exact_name_to_ids = lookup

    if _object_class_text_features is None and object_entity_names:
        cache_path = OBJECT_INDEX_DIR / "class_text_features_siglip2.npy"
        if cache_path.exists():
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == len(object_entity_names):
                _object_class_text_features = cached.astype(np.float32, copy=False)
                return

        print("Encoding object class names with SigLIP2 (one-time cache)...")
        batches: list[np.ndarray] = []
        batch_size = 128
        for start in range(0, len(object_entity_names), batch_size):
            batches.append(encode_texts(object_entity_names[start : start + batch_size]))
        _object_class_text_features = np.concatenate(batches, axis=0).astype(np.float32)
        np.save(cache_path, _object_class_text_features.astype(np.float16))
        print("Saved object class text cache:", cache_path)


def resolve_object_constraint_classes(label: str) -> list[dict[str, Any]]:
    if not OBJECT_INDEX_READY:
        return []
    _prepare_object_class_lookup()
    assert _object_exact_name_to_ids is not None
    assert _object_class_text_features is not None

    normalized = _normalized_object_name(label)
    exact_ids = _object_exact_name_to_ids.get(normalized, [])
    if exact_ids:
        return [
            {
                "class_id": int(class_id),
                "entity": object_entity_names[class_id],
                "similarity": 1.0,
                "match_type": "exact",
            }
            for class_id in exact_ids
        ]

    query_vec = encode_texts([label])[0]
    sims = _object_class_text_features @ query_vec
    k = min(OBJECT_CLASS_TOP_K, len(sims))
    if k <= 0:
        return []
    ids = np.argpartition(sims, -k)[-k:]
    ids = ids[np.argsort(sims[ids])[::-1]]

    matches: list[dict[str, Any]] = []
    for class_id in ids:
        similarity = float(sims[class_id])
        if similarity < OBJECT_CLASS_MIN_SIM:
            continue
        matches.append(
            {
                "class_id": int(class_id),
                "entity": object_entity_names[int(class_id)],
                "similarity": similarity,
                "match_type": "semantic",
            }
        )
    return matches


def build_object_query_plan(
    constraints: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not OBJECT_INDEX_READY or not constraints:
        return []

    plan: list[dict[str, Any]] = []
    for constraint in constraints:
        matches = resolve_object_constraint_classes(constraint["label"])
        if not matches:
            continue
        item = dict(constraint)
        item["matches"] = matches
        plan.append(item)
    return plan


def _cross_class_nms_count(
    frame_index: int,
    allowed_class_ids: set[int],
) -> tuple[int, float]:
    assert object_offsets is not None
    assert object_class_ids is not None
    assert object_scores is not None
    assert object_boxes is not None

    start = int(object_offsets[frame_index])
    end = int(object_offsets[frame_index + 1])
    if end <= start:
        return 0, 0.0

    ids = np.asarray(object_class_ids[start:end], dtype=np.int64)
    scores = np.asarray(object_scores[start:end], dtype=np.float32)
    boxes = np.asarray(object_boxes[start:end], dtype=np.float32)

    mask = np.fromiter(
        (int(class_id) in allowed_class_ids for class_id in ids),
        dtype=bool,
        count=len(ids),
    )
    mask &= scores >= OBJECT_QUERY_MIN_SCORE
    if not np.any(mask):
        return 0, 0.0

    scores = scores[mask]
    boxes = boxes[mask]
    order = np.argsort(scores)[::-1]
    kept: list[int] = []

    while order.size > 0:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]

        box = boxes[current]
        y1 = np.maximum(box[0], boxes[rest, 0])
        x1 = np.maximum(box[1], boxes[rest, 1])
        y2 = np.minimum(box[2], boxes[rest, 2])
        x2 = np.minimum(box[3], boxes[rest, 3])
        h = np.maximum(0.0, y2 - y1)
        w = np.maximum(0.0, x2 - x1)
        inter = h * w
        area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        area_b = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
            0.0, boxes[rest, 3] - boxes[rest, 1]
        )
        union = area_a + area_b - inter
        ious = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[ious < OBJECT_CROSS_CLASS_NMS_IOU]

    best_confidence = float(scores[kept[0]]) if kept else 0.0
    return len(kept), best_confidence


def _constraint_match_score(
    detected_count: int,
    best_confidence: float,
    expected_count: int | None,
    mode: str,
) -> float:
    if mode == "presence" or expected_count is None:
        if detected_count > 0:
            return 0.45 + 0.55 * min(1.0, best_confidence)
        return -0.45

    expected = max(0, int(expected_count))
    if mode == "exact":
        diff = abs(detected_count - expected)
        if diff == 0:
            return 1.0
        if diff == 1:
            return 0.20
        return max(-1.0, -0.30 * diff)

    if mode == "min":
        if detected_count >= expected:
            return 1.0
        return max(-1.0, -0.45 * (expected - detected_count))

    if mode == "max":
        if detected_count <= expected:
            return 1.0
        return max(-1.0, -0.45 * (detected_count - expected))

    return 0.0


def rerank_with_objects(
    ranked_results: list[dict[str, Any]],
    object_plan: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not OBJECT_INDEX_READY or not object_plan:
        output = []
        for result in ranked_results:
            item = result.copy()
            item["semantic_score"] = float(item["fusion_score"])
            item["object_score"] = 0.0
            item["object_factor"] = 1.0
            item["object_evidence"] = []
            item["final_score"] = float(item["fusion_score"])
            output.append(item)
        return output

    pool_size = min(OBJECT_CANDIDATE_POOL, len(ranked_results))
    pool = ranked_results[:pool_size]
    reranked: list[dict[str, Any]] = []

    for result in pool:
        frame_index = int(result["index"])
        evidence: list[dict[str, Any]] = []
        match_scores: list[float] = []

        for constraint in object_plan:
            class_ids = {int(match["class_id"]) for match in constraint["matches"]}
            detected_count, best_confidence = _cross_class_nms_count(
                frame_index, class_ids
            )
            match_score = _constraint_match_score(
                detected_count,
                best_confidence,
                constraint.get("count"),
                constraint.get("count_mode", "presence"),
            )
            match_scores.append(match_score)
            evidence.append(
                {
                    "label": constraint["label"],
                    "expected_count": constraint.get("count"),
                    "count_mode": constraint.get("count_mode", "presence"),
                    "detected_count": detected_count,
                    "best_confidence": best_confidence,
                    "match_score": match_score,
                }
            )

        object_score = float(np.mean(match_scores)) if match_scores else 0.0
        factor = float(
            np.clip(
                1.0 + OBJECT_RERANK_STRENGTH * object_score,
                OBJECT_FACTOR_MIN,
                OBJECT_FACTOR_MAX,
            )
        )

        item = result.copy()
        item["semantic_score"] = float(result["fusion_score"])
        item["object_score"] = object_score
        item["object_factor"] = factor
        item["object_evidence"] = evidence
        item["final_score"] = float(result["fusion_score"]) * factor
        reranked.append(item)

    # Keep candidates outside the rerank pool after the reranked pool. Normally
    # fused union <= 1500, but this preserves deterministic behavior if not.
    reranked.sort(
        key=lambda x: (
            x["final_score"],
            x.get("anchor_rank") is not None,
            x["semantic_score"],
        ),
        reverse=True,
    )
    if pool_size < len(ranked_results):
        for result in ranked_results[pool_size:]:
            item = result.copy()
            item["semantic_score"] = float(result["fusion_score"])
            item["object_score"] = 0.0
            item["object_factor"] = 1.0
            item["object_evidence"] = []
            item["final_score"] = float(result["fusion_score"])
            reranked.append(item)
    return reranked


def print_object_query_plan(object_plan: list[dict[str, Any]]) -> None:
    print("\n=== OBJECT QUERY PLAN ===")
    if not OBJECT_INDEX_READY:
        print("Object index: DISABLED (missing index files)")
        return
    if not object_plan:
        print("No explicit detector-style object constraints found in this query.")
        return

    for item in object_plan:
        count = item.get("count")
        mode = item.get("count_mode", "presence")
        count_text = "-" if count is None else str(count)
        print(f"- {item['label']} | count={count_text} | mode={mode}")
        for match in item["matches"]:
            print(
                f"    -> {match['entity']} [class_id={match['class_id']}] "
                f"sim={match['similarity']:.3f} ({match['match_type']})"
            )


# =========================================================
# Search all branches in one index scan
# =========================================================


def search_branches(
    branches: list[dict[str, Any]],
    top_k: int,
) -> dict[str, list[dict[str, Any]]]:
    if not branches:
        raise ValueError("branches must not be empty")

    top_k = min(int(top_k), features.shape[0])
    query_vectors = encode_texts([b["query"] for b in branches])
    branch_count = len(branches)

    best_scores = np.full((branch_count, top_k), -np.inf, dtype=np.float32)
    best_indices = np.full((branch_count, top_k), -1, dtype=np.int64)

    for start in range(0, features.shape[0], CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, features.shape[0])
        block = np.asarray(features[start:end], dtype=np.float32)
        scores_matrix = block @ query_vectors.T

        for branch_index in range(branch_count):
            scores = scores_matrix[:, branch_index]
            local_k = min(top_k, scores.shape[0])

            if local_k == scores.shape[0]:
                local_indices = np.arange(scores.shape[0])
            else:
                local_indices = np.argpartition(scores, -local_k)[-local_k:]

            candidate_scores = np.concatenate(
                [best_scores[branch_index], scores[local_indices]]
            )
            candidate_indices = np.concatenate(
                [best_indices[branch_index], local_indices + start]
            )

            selected_count = min(top_k, candidate_scores.shape[0])
            if selected_count == candidate_scores.shape[0]:
                selected = np.arange(candidate_scores.shape[0])
            else:
                selected = np.argpartition(
                    candidate_scores, -selected_count
                )[-selected_count:]

            best_scores[branch_index] = candidate_scores[selected]
            best_indices[branch_index] = candidate_indices[selected]

    results_by_branch: dict[str, list[dict[str, Any]]] = {}

    for branch_index, branch in enumerate(branches):
        order = np.argsort(best_scores[branch_index])[::-1]
        branch_results: list[dict[str, Any]] = []

        for rank_position in order:
            index = int(best_indices[branch_index, rank_position])
            if index < 0:
                continue
            record = metadata[index].copy()
            record["index"] = index
            record["cosine_score"] = float(
                best_scores[branch_index, rank_position]
            )
            branch_results.append(record)

        results_by_branch[branch["name"]] = branch_results

    return results_by_branch


# =========================================================
# Anchor-safe fusion
# =========================================================


def anchor_safe_fusion(
    branches: list[dict[str, Any]],
    results_by_branch: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Fuse branches while protecting the Google/English anchor.

    Score = strongest weighted reciprocal-rank contribution
            + small agreement bonus from the remaining branches.

    This is intentionally NOT ordinary RRF summation. A bad auxiliary rewrite
    cannot easily overpower a strong Google hit, while a candidate found only
    by Qwen can still be rescued into roughly the lower part of Top-100.
    """
    fused: dict[int, dict[str, Any]] = {}

    for branch in branches:
        branch_name = branch["name"]
        weight = float(branch["weight"])
        kind = branch["kind"]

        for rank, result in enumerate(results_by_branch[branch_name], start=1):
            index = int(result["index"])
            contribution = weight / (RRF_K + rank)

            if index not in fused:
                item = result.copy()
                item["branch_ranks"] = {}
                item["branch_cosines"] = {}
                item["branch_contributions"] = {}
                item["anchor_rank"] = None
                fused[index] = item

            item = fused[index]
            item["branch_ranks"][branch_name] = rank
            item["branch_cosines"][branch_name] = result["cosine_score"]
            item["branch_contributions"][branch_name] = contribution
            if kind == "anchor":
                item["anchor_rank"] = rank

    for item in fused.values():
        contributions = sorted(
            item["branch_contributions"].values(), reverse=True
        )
        strongest = contributions[0]
        agreement = sum(contributions[1:])
        item["fusion_score"] = strongest + FUSION_AGREEMENT_BONUS * agreement
        item["branch_hits"] = len(contributions)
        item["best_branch_rank"] = min(item["branch_ranks"].values())

    return sorted(
        fused.values(),
        key=lambda x: (
            x["fusion_score"],
            x["anchor_rank"] is not None,
            max(x["branch_cosines"].values()),
        ),
        reverse=True,
    )


# =========================================================
# Result selection
# =========================================================


def add_display_fields(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rank, result in enumerate(results, start=1):
        item = result.copy()
        item["rank"] = rank
        item["score"] = item.get("final_score", item["fusion_score"])
        output.append(item)
    return output


def select_raw_results(
    ranked_results: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    return add_display_fields(ranked_results[:top_k])


def select_diverse_results(
    ranked_results: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    if MAX_FRAMES_PER_VIDEO is None:
        return select_raw_results(ranked_results, top_k)

    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for result in ranked_results:
        video_id = result["video_id"]
        if counts.get(video_id, 0) >= MAX_FRAMES_PER_VIDEO:
            continue
        counts[video_id] = counts.get(video_id, 0) + 1
        selected.append(result)
        if len(selected) >= top_k:
            break
    return add_display_fields(selected)


# =========================================================
# Diagnostics + outputs
# =========================================================


def print_branch_previews(
    branches: list[dict[str, Any]],
    results_by_branch: dict[str, list[dict[str, Any]]],
) -> None:
    print("\n=== RETRIEVAL BRANCHES ===")
    for branch in branches:
        print(
            f"\n[{branch['name']}] kind={branch['kind']} "
            f"weight={branch['weight']:.2f}"
        )
        print("Query:", branch["query"])
        for rank, result in enumerate(
            results_by_branch[branch["name"]][:BRANCH_PREVIEW_K], start=1
        ):
            print(
                f"  {rank:02d}. {result['video_id']} | "
                f"{result['keyframe_id']} | cos={result['cosine_score']:.4f}"
            )


def print_final_results(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    for result in results:
        semantic = float(result.get("semantic_score", result["fusion_score"]))
        final_score = float(result.get("final_score", result["fusion_score"]))
        object_score = float(result.get("object_score", 0.0))
        evidence = result.get("object_evidence", [])
        evidence_text = ""
        if evidence:
            parts = []
            for ev in evidence:
                expected = ev.get("expected_count")
                expected_text = "?" if expected is None else str(expected)
                parts.append(f"{ev['label']}:{ev['detected_count']}/{expected_text}")
            evidence_text = " | obj=[" + ", ".join(parts) + "]"
        print(
            f"{result['rank']:03d}. {result['video_id']} | "
            f"{result['keyframe_id']} | final={final_score:.6f} | "
            f"sem={semantic:.6f} | obj={object_score:+.3f} | "
            f"anchor={result.get('anchor_rank') or '-'}{evidence_text}"
        )


def create_contact_sheet(
    results: list[dict[str, Any]], output_name: str
) -> Path:
    if not results:
        raise ValueError("results must not be empty")

    rows = ceil(len(results) / SHEET_COLUMNS)
    canvas = Image.new(
        "RGB",
        (
            SHEET_COLUMNS * THUMB_WIDTH,
            rows * (THUMB_HEIGHT + LABEL_HEIGHT),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for rank, result in enumerate(results, start=1):
        pos = rank - 1
        col = pos % SHEET_COLUMNS
        row = pos // SHEET_COLUMNS
        x = col * THUMB_WIDTH
        y = row * (THUMB_HEIGHT + LABEL_HEIGHT)
        image_path = ROOT / result["keyframe_path"]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                thumb = ImageOps.contain(
                    image, (THUMB_WIDTH - 10, THUMB_HEIGHT - 10)
                )
                px = x + (THUMB_WIDTH - thumb.width) // 2
                py = y + (THUMB_HEIGHT - thumb.height) // 2
                canvas.paste(thumb, (px, py))
        except Exception as exc:
            draw.text((x + 5, y + 5), f"Image error: {exc}", fill="black")

        draw.text(
            (x + 5, y + THUMB_HEIGHT + 4),
            f"{rank}. {result['video_id']}/{result['keyframe_id']}",
            fill="black",
        )
        draw.text(
            (x + 5, y + THUMB_HEIGHT + 24),
            f"F={result.get('final_score', result['fusion_score']):.5f} "
            f"S={result.get('semantic_score', result['fusion_score']):.5f} "
            f"O={result.get('object_score', 0.0):+.2f}",
            fill="black",
        )

    output_path = OUTPUT_DIR / output_name
    canvas.save(output_path, quality=95)
    return output_path


def save_results_json(
    output_name: str,
    query_original: str,
    build_info: dict[str, Any],
    branches: list[dict[str, Any]],
    object_plan: list[dict[str, Any]],
    results: list[dict[str, Any]],
    result_kind: str,
    timing: dict[str, float],
) -> Path:
    output_path = OUTPUT_DIR / output_name
    payload = {
        "query_original": query_original,
        **build_info,
        "branch_top_k": BRANCH_TOP_K,
        "final_top_k": FINAL_TOP_K,
        "result_kind": result_kind,
        "max_frames_per_video": (
            MAX_FRAMES_PER_VIDEO if result_kind == "diverse" else None
        ),
        "fusion": {
            "type": "anchor_safe",
            "rrf_k": RRF_K,
            "agreement_bonus": FUSION_AGREEMENT_BONUS,
        },
        "branches": branches,
        "object_query_plan": object_plan,
        "object_rerank": {
            "enabled": bool(OBJECT_INDEX_READY and object_plan),
            "candidate_pool": OBJECT_CANDIDATE_POOL,
            "query_min_score": OBJECT_QUERY_MIN_SCORE,
            "cross_class_nms_iou": OBJECT_CROSS_CLASS_NMS_IOU,
            "rerank_strength": OBJECT_RERANK_STRENGTH,
        },
        "timing_seconds": timing,
        "results": results,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path


# =========================================================
# Main loop
# =========================================================

while True:
    print()
    query_original = input("Query Vietnamese/English (blank to exit): ").strip()
    if not query_original:
        break

    total_start = time.perf_counter()

    build_start = time.perf_counter()
    branches, build_info, object_constraints = build_english_branches(query_original)
    object_plan = build_object_query_plan(object_constraints)
    build_time = time.perf_counter() - build_start

    print("\nQueries used for retrieval:")
    for branch in branches:
        print(
            f"  {branch['name']} ({branch['kind']}, "
            f"weight={branch['weight']:.2f}): {branch['query']}"
        )

    if build_info.get("translation_provider"):
        print("Translation provider:", build_info["translation_provider"])
    print_object_query_plan(object_plan)

    search_start = time.perf_counter()
    results_by_branch = search_branches(branches, BRANCH_TOP_K)
    search_time = time.perf_counter() - search_start

    print_branch_previews(branches, results_by_branch)

    fusion_start = time.perf_counter()
    fused = anchor_safe_fusion(branches, results_by_branch)
    semantic_raw_results = select_raw_results(fused, FINAL_TOP_K)
    fusion_time = time.perf_counter() - fusion_start

    object_start = time.perf_counter()
    object_ranked = rerank_with_objects(fused, object_plan)
    raw_results = select_raw_results(object_ranked, FINAL_TOP_K)
    diverse_results = select_diverse_results(object_ranked, FINAL_TOP_K)
    object_time = time.perf_counter() - object_start

    total_time = time.perf_counter() - total_start
    timing = {
        "query_build": build_time,
        "search": search_time,
        "fusion": fusion_time,
        "object_rerank": object_time,
        "total": total_time,
    }

    print_final_results("SEMANTIC TOP 100 (BEFORE OBJECT RERANK)", semantic_raw_results)
    print_final_results("OBJECT-AWARE TOP 100", raw_results)
    print("\nTiming:")
    print(f"  query build   : {build_time:.3f}s")
    print(f"  search        : {search_time:.3f}s")
    print(f"  fusion        : {fusion_time:.3f}s")
    print(f"  object rerank : {object_time:.3f}s")
    print(f"  TOTAL         : {total_time:.3f}s")

    semantic_image = create_contact_sheet(
        semantic_raw_results, "siglip2_semantic_results.jpg"
    )
    object_image = create_contact_sheet(raw_results, "siglip2_object_results.jpg")
    diverse_image = create_contact_sheet(
        diverse_results, "siglip2_object_diverse_results.jpg"
    )
    semantic_json = save_results_json(
        "siglip2_semantic_results.json",
        query_original,
        build_info,
        branches,
        object_plan,
        semantic_raw_results,
        "semantic_raw",
        timing,
    )
    object_json = save_results_json(
        "siglip2_object_results.json",
        query_original,
        build_info,
        branches,
        object_plan,
        raw_results,
        "object_raw",
        timing,
    )
    diverse_json = save_results_json(
        "siglip2_object_diverse_results.json",
        query_original,
        build_info,
        branches,
        object_plan,
        diverse_results,
        "object_diverse",
        timing,
    )

    print("\nSaved semantic image:", semantic_image)
    print("Saved object image:", object_image)
    print("Saved diverse image:", diverse_image)
    print("Saved semantic JSON:", semantic_json)
    print("Saved object JSON:", object_json)
    print("Saved diverse JSON:", diverse_json)

    if os.name == "nt":
        os.startfile(object_image)

