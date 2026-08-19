"""
Module loi: nap index da xay va cho phep tim kiem bang cau truy van
tieng Viet (hoac tieng Anh). Dung lai module nay trong app.py hoac
bat ky script nao khac (vi du: mot script cham diem tu dong).
"""

import numpy as np
import torch
import transformers
from multilingual_clip import pt_multilingual_clip

import config
from utils import load_json

try:
    import faiss
except ImportError as e:
    raise ImportError("Chua cai faiss. Chay: pip install faiss-cpu") from e


class SearchEngine:
    def __init__(self):
        print("Dang nap FAISS index...")
        self.index = faiss.read_index(config.FAISS_INDEX_PATH)
        self.mapping = load_json(config.INDEX_MAPPING_PATH)

        print("Dang nap model text da ngon ngu (M-CLIP)...")
        self.text_model = pt_multilingual_clip.MultilingualCLIP.from_pretrained(
            config.MCLIP_MODEL_NAME
        ).to(config.DEVICE).eval()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(config.MCLIP_MODEL_NAME)

    @torch.no_grad()
    def encode_query(self, text: str) -> np.ndarray:
        emb = self.text_model.forward([text], self.tokenizer)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype("float32")

    def search(self, text: str, top_k: int = config.TOP_K_DEFAULT):
        """
        Tra ve danh sach ket qua, moi ket qua gom:
            video_id, frame_id, timestamp_sec, score, path
        Sap xep theo do lien quan giam dan - dung dinh dang can de nop
        bai Textual KIS (video_id, frame_id).
        """
        query_emb = self.encode_query(text)
        scores, indices = self.index.search(query_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            item = dict(self.mapping[idx])
            item["score"] = float(score)
            results.append(item)
        return results
