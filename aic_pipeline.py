"""
AIC2026 - Task 1.2 Visual Q&A
Module dung chung cho Phase 1 (Retrieval) va Phase 2 (VQA), chay LOCAL tren may
(khong phai Colab). Import module nay tu Phase1_Retrieval.ipynb va
Phase2_VQA_Pipeline.ipynb thay vi copy-paste code lap lai giua 2 notebook.

LUU Y CHECKPOINT: CLIP_MODEL_NAME / CLIP_PRETRAINED phai khop CHINH XAC voi
checkpoint da dung o Phase 0 (chay tren Colab) khi encode keyframe thanh .npy.
Neu doi o day ma Phase 0 khong doi theo (hoac nguoc lai) thi 2 khong gian vector
khong so sanh duoc voi nhau.
"""

import csv
import json
import os
import pickle
import re
from collections import defaultdict

import faiss
import numpy as np
import open_clip
import pandas as pd
import requests
import torch
from PIL import Image
from rank_bm25 import BM25Okapi

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"  # phai khop Phase 0

OLLAMA_URL = "http://localhost:11434/api/generate"
# Doi tam sang model ban da co san (llama3.2:3b) de khong phai cho tai them.
# Neu muon chat luong tach cau/JSON tot hon (nhat la cau hoi tieng Viet phuc tap),
# co the `ollama pull qwen2.5:7b` roi doi lai gia tri nay thanh "qwen2.5:7b".
OLLAMA_MODEL_NAME = "llama3.2:3b"

VQA_MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"


# ============================================================
# Phase 1 - Module 1: Query Parser (Ollama local)
# ============================================================

QUERY_PROMPT_TEMPLATE = """Ban la bo phan tich truy van cho he thong tim kiem video. Dau vao la 1 doan mo ta su kien + cau hoi bang tieng Viet.

Dau vao: "{query}"

Nhiem vu cua ban:
1. Doc ky dau vao, xac dinh CANH QUAY / SU KIEN dang duoc mo ta.
2. Viet ra 3 cau mo ta canh quay do bang TIENG ANH (dung de tim video bang CLIP) -
   day PHAI la mo ta THAT dua tren noi dung dau vao, KHONG duoc de nguyen vi du hay
   chep lai bat ky cau mau nao.
3. Xac dinh cau hoi can tra loi (giu nguyen tieng Viet nhu trong dau vao).
4. Chon 1 loai cau tra loi phu hop nhat trong 5 loai: NUMBER, COLOR, OBJECT, ACTION, TEXT.

CANH BAO QUAN TRONG: day la vi du CAU TRUC (khong phai noi dung de chep):
Input mau: "Nguoi dan ong mac ao xanh dang lai xe may."
Output mau: {{"visual_search_query_variants": ["a man in a blue shirt riding a motorbike", "a man wearing blue clothes on a motorcycle", "motorbike rider in blue shirt"], "target_question": "Nguoi dan ong mac ao mau gi?", "expected_answer_type": "COLOR"}}

Bay gio hay tao output THAT cho dau vao ben tren. Chi tra ve DUY NHAT 1 JSON object,
khong giai thich gi them, dung dung format:
{{"visual_search_query_variants": [...], "target_question": "...", "expected_answer_type": "..."}}"""


def _extract_json(raw_text: str) -> dict:
    """LLM hay boc JSON trong ```json ... ``` hoac them text thua truoc/sau - hoac te hon,
    lap lai ca vi du trong prompt roi moi in JSON that ngay sau, thanh ra co 2 khoi JSON
    dinh lien nhau. Vi vay KHONG dung regex tham lam (\\{.*\\}) vi no se gop ca 2 khoi lam
    mot chuoi khong hop le (loi 'Extra data'). Thay vao do, dem ngoac { } can bang de chi
    lay dung KHOI JSON HOAN CHINH DAU TIEN, bo qua moi thu sau do."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    start = raw_text.find("{")
    if start == -1:
        raise ValueError("Khong tim thay '{' nao trong output LLM")

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw_text)):
        ch = raw_text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(raw_text[start:i + 1])
    raise ValueError("JSON khong can bang ngoac { } trong output LLM")


def parse_query(query: str, model_name: str = OLLAMA_MODEL_NAME, timeout: int = 60) -> dict:
    """Goi Ollama LOCAL (http://localhost:11434) - can Ollama app da cai va dang chay,
    va model_name da duoc `ollama pull` xong truoc do."""
    prompt = QUERY_PROMPT_TEMPLATE.format(query=query)
    default_fallback = {
        "visual_search_query_variants": [query],
        "target_question": query,
        "expected_answer_type": "TEXT",
    }
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0.3}},
            timeout=timeout,
        )
        response.raise_for_status()
        raw_output = response.json()["response"]
        parsed = _extract_json(raw_output)
        for key in ["visual_search_query_variants", "target_question", "expected_answer_type"]:
            if key not in parsed:
                raise ValueError(f"Thieu field '{key}' trong output LLM")
        # QUAN TRONG: neu variants la mang rong (model ne khong dien gi), CLIP se khong co
        # gi de encode -> retrieval tra ve 0 candidate -> submission rong (da gap thuc te).
        # Phai coi day la loi de fallback, khong duoc tra ve mang rong.
        variants = parsed["visual_search_query_variants"]
        if not isinstance(variants, list) or not any(str(v).strip() for v in variants):
            raise ValueError(f"visual_search_query_variants rong hoac khong hop le: {variants!r}")
        parsed["visual_search_query_variants"] = [str(v).strip() for v in variants if str(v).strip()]
        if not str(parsed.get("target_question", "")).strip():
            parsed["target_question"] = query
        if parsed["expected_answer_type"] not in ["NUMBER", "COLOR", "OBJECT", "ACTION", "TEXT"]:
            parsed["expected_answer_type"] = "TEXT"
        return parsed
    except Exception as e:
        print(f"[query_parser] LOI khi goi Ollama, dung fallback: {repr(e)}")
        return default_fallback


# ============================================================
# Phase 1 - Module 2: Index builders (FAISS / BM25 / Object inverted index)
# ============================================================

def build_faiss_index(clip_features_dir: str, out_index_path: str, out_mapping_path: str):
    os.makedirs(os.path.dirname(out_index_path), exist_ok=True)
    os.makedirs(os.path.dirname(out_mapping_path), exist_ok=True)

    all_vectors = []
    mapping = []  # mapping[i] = (video_id, keyframe_idx) cho row thu i trong index

    for fname in sorted(os.listdir(clip_features_dir)):
        if not fname.endswith(".npy"):
            continue
        video_id = os.path.splitext(fname)[0]
        vectors = np.load(os.path.join(clip_features_dir, fname))
        all_vectors.append(vectors)
        mapping.extend([(video_id, i) for i in range(vectors.shape[0])])

    if not all_vectors:
        raise ValueError(f"Khong tim thay file .npy nao trong {clip_features_dir}")

    matrix = np.concatenate(all_vectors, axis=0).astype(np.float32)
    faiss.normalize_L2(matrix)

    dim = matrix.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    faiss.write_index(index, out_index_path)
    with open(out_mapping_path, "wb") as f:
        pickle.dump(mapping, f)

    return index.ntotal, dim


def _simple_tokenize(text: str):
    return text.lower().split()


def build_bm25_index(media_info_dir: str, out_index_path: str):
    os.makedirs(os.path.dirname(out_index_path), exist_ok=True)
    video_ids, corpus_tokens = [], []

    for root, _, files in os.walk(media_info_dir):  # de quy, phong truong hop co them thu muc con
        for fname in sorted(files):
            if not fname.endswith(".json"):
                continue
            video_id = os.path.splitext(fname)[0]
            with open(os.path.join(root, fname), encoding="utf-8") as f:
                info = json.load(f)
            text_parts = [
                info.get("title", ""),
                info.get("description", ""),
                " ".join(info.get("keywords", [])),
            ]
            video_ids.append(video_id)
            corpus_tokens.append(_simple_tokenize(" ".join(text_parts)))

    if not video_ids:
        raise ValueError(f"Khong tim thay file .json nao trong {media_info_dir} (ke ca thu muc con).")

    bm25 = BM25Okapi(corpus_tokens)
    with open(out_index_path, "wb") as f:
        pickle.dump({"bm25": bm25, "video_ids": video_ids}, f)

    return len(video_ids)


def build_object_inverted_index(objects_dir: str, out_path: str, score_threshold: float = 0.4):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    inverted_index = defaultdict(list)

    for video_id in sorted(os.listdir(objects_dir)):
        video_obj_dir = os.path.join(objects_dir, video_id)
        if not os.path.isdir(video_obj_dir):
            continue
        for fname in sorted(os.listdir(video_obj_dir)):
            if not fname.endswith(".json"):
                continue
            keyframe_idx = int(os.path.splitext(fname)[0])
            with open(os.path.join(video_obj_dir, fname), encoding="utf-8") as f:
                detections = json.load(f)
            classes = detections.get("detection_class_entities", [])
            scores = detections.get("detection_scores", [])
            for cls, score in zip(classes, scores):
                if score >= score_threshold:
                    inverted_index[cls.lower()].append((video_id, keyframe_idx))

    inverted_index = dict(inverted_index)
    with open(out_path, "wb") as f:
        pickle.dump(inverted_index, f)

    return len(inverted_index)


# ============================================================
# Phase 1 - Module 3: Hybrid Retriever
# ============================================================

class HybridRetriever:
    """Load FAISS/BM25/Object index DUNG 1 LAN luc khoi tao (khac ban Colab cu load
    lai tu dia moi lan goi search() - cham khong can thiet khi chay nhieu query)."""

    def __init__(self, faiss_index_path, faiss_mapping_path, bm25_index_path,
                 object_inverted_path, clip_bm25_weight=(0.8, 0.2), device=None):
        self.clip_weight, self.bm25_weight = clip_bm25_weight
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.faiss_index = faiss.read_index(faiss_index_path)
        with open(faiss_mapping_path, "rb") as f:
            self.faiss_mapping = pickle.load(f)

        with open(bm25_index_path, "rb") as f:
            bm25_data = pickle.load(f)
        self.bm25, self.bm25_video_ids = bm25_data["bm25"], bm25_data["video_ids"]

        with open(object_inverted_path, "rb") as f:
            self.object_inverted_index = pickle.load(f)

        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=self.device
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

    def _faiss_search(self, query_vector: np.ndarray, top_k: int):
        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query_vector)
        scores, indices = self.faiss_index.search(query_vector, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            video_id, keyframe_idx = self.faiss_mapping[idx]
            results.append({"video_id": video_id, "keyframe_idx": keyframe_idx, "score": float(score)})
        return results

    def _bm25_search(self, query_text: str, top_k: int):
        scores = self.bm25.get_scores(_simple_tokenize(query_text))
        ranked = sorted(zip(self.bm25_video_ids, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"video_id": vid, "score": float(score)} for vid, score in ranked]

    def _filter_by_objects(self, object_classes, candidate_keys):
        matched = set()
        for cls in object_classes:
            matched.update(self.object_inverted_index.get(cls.lower(), []))
        return matched & candidate_keys

    def encode_text_variants(self, variants: list) -> list:
        with torch.no_grad():
            tokens = self.tokenizer(variants).to(self.device)
            features = self.clip_model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)
        return [f.cpu().numpy() for f in features]

    def retrieve(self, visual_search_query_variants: list, raw_query_text: str,
                 object_classes: list = None, top_k_coarse: int = 50, top_k_final: int = 20) -> list:
        # Stage 1: CLIP search cho tung bien the, fuse bang MAX
        query_vectors = self.encode_text_variants(visual_search_query_variants)
        clip_scores = defaultdict(float)
        for qvec in query_vectors:
            for r in self._faiss_search(qvec, top_k_coarse):
                key = (r["video_id"], r["keyframe_idx"])
                clip_scores[key] = max(clip_scores[key], r["score"])

        # Stage 1b: BM25 theo video (khong co granularity keyframe)
        bm25_results = self._bm25_search(raw_query_text, top_k_coarse)
        bm25_scores_by_video = {r["video_id"]: r["score"] for r in bm25_results}
        max_bm25 = max(bm25_scores_by_video.values(), default=1.0) or 1.0

        # Stage 2: Fuse CLIP + BM25
        fused_scores = {}
        for (video_id, keyframe_idx), clip_score in clip_scores.items():
            bm25_score_norm = bm25_scores_by_video.get(video_id, 0.0) / max_bm25
            fused_scores[(video_id, keyframe_idx)] = (
                self.clip_weight * clip_score + self.bm25_weight * bm25_score_norm
            )

        # Stage 3: Object boost (tuy chon)
        if object_classes:
            matched = self._filter_by_objects(object_classes, set(fused_scores.keys()))
            for key in matched:
                fused_scores[key] *= 1.2

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k_final]
        return [{"video_id": vid, "keyframe_idx": kf, "score": float(score)} for (vid, kf), score in ranked]


# ============================================================
# Phase 2 - Module 4: VQA Reasoner (Qwen2-VL-2B-Instruct, 4-bit, GPU local)
# ============================================================

VQA_PROMPT_TEMPLATE = """Nhin ky (cac) hinh anh duoc cung cap va tra loi cau hoi sau, CHI dua vao noi dung hinh anh.

Cau hoi: {question}

Tra loi bang mot cum tu ngan (1-5 tu), khong giai thich, khong lap lai cau hoi,
khong dung dau ngoac kep, khong viet chu "Tra loi:" hay bat ky nhan nao khac -
chi viet dung noi dung cau tra loi.

Cau tra loi:"""

_VQA_LABEL_PREFIX_RE = re.compile(
    r"^(tra\s*loi|answer|dap\s*an)\s*[:\-]\s*", re.IGNORECASE
)


def _strip_leading_label(answer: str) -> str:
    """Model hay chen nhan dan dau kieu 'Cau tra loi: 1' hoac 'Câu hỏi của bạn là: ...'
    (co dau tieng Viet, regex ASCII o tren khong bat duoc). Neu co dau ':' som trong
    chuoi va phan truoc do ngan (giong nhan chu khong phai noi dung), cat bo phan do."""
    answer = _VQA_LABEL_PREFIX_RE.sub("", answer).strip()
    if ":" in answer[:40]:
        prefix, _, rest = answer.partition(":")
        # QUAN TRONG: khong doi hoi rest phai non-empty. Neu model chi in ra dung
        # cai nhan ("Cau tra loi:") roi dung lai, rest se la rong - dung y, vi day
        # la dau hieu model KHONG tra loi gi ca, phai de answer() coi la thieu noi
        # dung va fallback sang "khong xac dinh", khong duoc giu nguyen chu nhan.
        if len(prefix.split()) <= 6:
            answer = rest.strip()
    return answer


def _is_echo_of_question(answer: str, question: str) -> bool:
    """Phat hien truong hop model khong tra loi ma chep lai (mot phan) cau hoi.
    KHONG duoc mien tru theo do dai cau tra loi - cau hoi ngan (<=6 tu) van co the
    bi model chep nguyen lam "cau tra loi", nhu da thay trong thuc te."""
    ans_words = set(_simple_tokenize(answer))
    q_words = set(_simple_tokenize(question))
    if not q_words or not ans_words:
        return False
    overlap = len(ans_words & q_words) / len(q_words)
    return overlap > 0.5


class VQAReasoner:
    def __init__(self, device=None, model_name: str = VQA_MODEL_NAME):
        # Import o day (khong o dau file) de Phase1_Retrieval.ipynb khong bat buoc
        # phai cai transformers/bitsandbytes neu chi can chay retrieval.
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        # Dung thang Qwen2VLForConditionalGeneration thay vi AutoModelForVision2Seq:
        # 1 so ban transformers khong map dung Qwen2VLConfig vao AutoModelForVision2Seq,
        # gay loi "ValueError: Unrecognized configuration class ... for AutoModelForVision2Seq".
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, quantization_config=quant_config, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_name)

    def _get_neighbor_frames(self, video_id, keyframe_idx, keyframe_dir, map_keyframes_dir, n_neighbors=1):
        df = pd.read_csv(os.path.join(map_keyframes_dir, f"{video_id}.csv"))
        matches = df[df["n"] == keyframe_idx]
        if matches.empty:
            raise IndexError(f"keyframe_idx={keyframe_idx} khong ton tai trong {video_id}.csv")
        center_idx = matches.index[0]
        lo = max(0, center_idx - n_neighbors)
        hi = min(len(df) - 1, center_idx + n_neighbors)

        images = []
        for i in range(lo, hi + 1):
            n = df.iloc[i]["n"]
            img_path = os.path.join(keyframe_dir, video_id, f"{int(n):04d}.jpg")
            images.append(Image.open(img_path).convert("RGB"))
        return images

    def _extract_json(self, raw_text: str) -> dict:
        # Dung chung logic dem ngoac can bang voi _extract_json o module-level (xem
        # docstring o do) de tranh loi 'Extra data' khi model in du 2 khoi JSON.
        return _extract_json(raw_text)

    def answer(self, video_id: str, keyframe_idx: int, question: str, expected_answer_type: str,
               keyframe_dir: str, map_keyframes_dir: str, objects_dir: str = None) -> dict:
        if expected_answer_type == "ACTION":
            images = self._get_neighbor_frames(video_id, keyframe_idx, keyframe_dir, map_keyframes_dir, n_neighbors=1)
        else:
            img_path = os.path.join(keyframe_dir, video_id, f"{keyframe_idx:04d}.jpg")
            images = [Image.open(img_path).convert("RGB")]

        prompt = VQA_PROMPT_TEMPLATE.format(question=question)
        messages = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]}]
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(text=[text_prompt], images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=30, do_sample=False)
        output_text = self.processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]

        # Model 2B khong dang tin cay khi bi bat tra ve JSON co san placeholder (hay copy
        # nguyen chu mau thay vi dien cau tra loi that). Uu tien doc plain text truc tiep;
        # neu vo tinh model van tra JSON hop le thi van nhan duoc, khong ep buoc format.
        answer = output_text.strip()
        confidence = 0.6
        try:
            parsed = self._extract_json(output_text)
            candidate = str(parsed.get("answer", "")).strip()
            if candidate:
                answer = candidate
                confidence = float(parsed.get("confidence", confidence))
        except Exception:
            pass

        answer = answer.split("\n")[0].strip()
        answer = _strip_leading_label(answer).strip('"“”\'')

        # Model VQA nho hay "ham" mo ta dai dong (vd "The image shows...") thay vi
        # tra loi ngan nhu yeu cau. Cat bot cho gon, uu tien cau/mo ta dau tien.
        if len(answer.split()) > 12:
            first_sentence = re.split(r"[.\n]", answer, maxsplit=1)[0].strip()
            answer = first_sentence if first_sentence else " ".join(answer.split()[:12])

        if not answer or _is_echo_of_question(answer, question):
            print(f"[vqa_reasoner] Fallback ve 'khong xac dinh' (answer rong hoac echo cau hoi) | raw output goc: {output_text[:200]!r}")
            answer = "khong xac dinh"
            confidence = 0.1

        if objects_dir and expected_answer_type in ("NUMBER", "OBJECT"):
            try:
                with open(os.path.join(objects_dir, video_id, f"{keyframe_idx:04d}.json")) as f:
                    obj_data = json.load(f)
                if obj_data.get("detection_scores"):
                    avg_obj_score = sum(obj_data["detection_scores"]) / len(obj_data["detection_scores"])
                    confidence = (confidence + avg_obj_score) / 2
            except FileNotFoundError:
                pass

        return {"video_id": video_id, "keyframe_idx": keyframe_idx, "answer": answer, "confidence": confidence}


# ============================================================
# Phase 2 - Module 5: Pipeline tong
# ============================================================

def _keyframe_idx_to_frame_id(video_id: str, keyframe_idx: int, map_keyframes_dir: str) -> int:
    df = pd.read_csv(os.path.join(map_keyframes_dir, f"{video_id}.csv"))
    row = df[df["n"] == keyframe_idx].iloc[0]
    return int(row["frame_idx"])


def run_pipeline(raw_query: str, retriever: HybridRetriever, vqa_reasoner: VQAReasoner,
                  map_keyframes_dir: str, keyframe_dir: str, objects_dir: str,
                  retrieval_top_k_coarse: int = 50, vqa_top_k: int = 20) -> list:
    """
    LUU Y: R-Score cua Q&A (theo Thong_tin_vong_So_tuyen_AIC2026.pdf) chi tinh la
    DUNG khi ca 3 dieu kien cung dat: video khop GT + frame_id trong khoang [s,e] +
    answer khop ngu nghia. Muon tang co hoi trung o R@20/50/100 (Final Score la
    trung binh R@{1,5,20,50,100}), cach dung la TANG vqa_top_k (chay VQA that tren
    nhieu candidate hon), khong phai non them dong answer rong de "don" so dong.
    """
    parsed = parse_query(raw_query)

    candidates = retriever.retrieve(
        visual_search_query_variants=parsed["visual_search_query_variants"],
        raw_query_text=raw_query,
        object_classes=None,  # co the nang cap sau: tu trich object_classes tu target_question
        top_k_coarse=retrieval_top_k_coarse,
        top_k_final=vqa_top_k,
    )

    submission_rows = []
    for cand in candidates:
        video_id, keyframe_idx = cand["video_id"], cand["keyframe_idx"]

        try:
            frame_id = _keyframe_idx_to_frame_id(video_id, keyframe_idx, map_keyframes_dir)
        except (FileNotFoundError, IndexError) as e:
            print(f"[pipeline] LOI resolve frame_id cho {video_id}/{keyframe_idx}: {repr(e)} - bo qua")
            continue

        try:
            vqa_result = vqa_reasoner.answer(
                video_id=video_id, keyframe_idx=keyframe_idx,
                question=parsed["target_question"], expected_answer_type=parsed["expected_answer_type"],
                keyframe_dir=keyframe_dir, map_keyframes_dir=map_keyframes_dir, objects_dir=objects_dir,
            )
        except Exception as e:
            print(f"[pipeline] LOI VQA cho {video_id}/{keyframe_idx}: {repr(e)} - bo qua candidate nay")
            continue

        final_score = cand["score"] * vqa_result["confidence"]
        submission_rows.append({
            "video_id": video_id, "frame_id": frame_id,
            "answer": vqa_result["answer"], "final_score": final_score,
        })

    submission_rows.sort(key=lambda x: x["final_score"], reverse=True)
    return submission_rows


def export_submission_csv(submission_rows: list, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in submission_rows:
            writer.writerow([row["video_id"], row["frame_id"], row["answer"]])
    print(f"Da xuat {len(submission_rows)} dong vao {out_path}")