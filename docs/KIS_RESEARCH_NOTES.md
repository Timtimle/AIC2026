# Research basis and engineering decisions

This document records why modules exist or were rejected. It is not a claim that every referenced method has already improved the local AIC split; local ablation remains the acceptance criterion.

## 1. SigLIP 2 — keep as primary retriever

**Tschannen et al., “SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features”, 2025.**  
https://arxiv.org/abs/2502.14786

SigLIP 2 reports gains over SigLIP across image-text retrieval and multilingual understanding. The project already owns a complete 177,321-vector SigLIP2 index and hand tests show strong basic semantic retrieval, so replacing it before an ablation would throw away a working, precomputed asset.

Decision: **keep SigLIP2 as the mandatory fast anchor**.

## 2. Perception Encoder — optional complementary recall

**Bolya et al., “Perception Encoder: The best visual embeddings are not at the output of the network”, 2025.**  
https://arxiv.org/abs/2504.13181  
Official code: https://github.com/facebookresearch/perception_models

PE-Core is designed for contrastive vision-language retrieval and the official release reports strong image/video retrieval results. A second embedding family can rescue cases missed by one encoder, but it also costs another offline index and another query encoding/search.

Decision: **use the already-generated PE-Core-L14-336 (1024-D) bank as a prepared complementary branch, but never trust raw row order**. `scripts/import_pecore_index.py` validates a one-to-one `(video_id,keyframe_id)` key set against canonical SigLIP metadata and reorders safely when required. The live UI exposes FAST/SigLIP-only and PE-rescue modes so PE can be bypassed immediately if local p95/Recall@K ablation does not justify it.

## 3. MERVIN — direct evidence for multimodal AIC retrieval

**Pham-Nguyen et al., “MERVIN: A Unified Framework for Multimodal Event Retrieval in Vietnamese News Videos”, 2026.**  
https://arxiv.org/abs/2605.16120

MERVIN is directly tied to AI Challenge HCMC 2025 and combines Perception Encoder visual features, transcripts and video summaries. It is strong evidence that multimodal side information is relevant to this exact family of datasets.

Decision: **support PE plus offline transcript/summary retrieval, but route them selectively instead of forcing every modality into every query**.

## 4. U-CESE — temporal captions and efficient unified retrieval

**Le et al., “U-CESE: Unified Clip-based Event Search Engine for AI Challenge HCMC 2025”, 2026.**  
https://arxiv.org/abs/2605.23274

U-CESE emphasizes unified large-scale retrieval, lightweight keyframe extraction and ReCap temporally consistent captioning. For single-moment KIS, the useful transferable lesson is that contextual captions can add semantics global visual embeddings miss; the full clip/event machinery is not required.

Decision: **provide a caption side-index interface; do not force TRAKE/DANTE-style temporal alignment into KIS**.

## 5. Vortex — RRF and multimodal metadata

**Nguyen et al., “Multi-Modal Fusion System for Intelligent Video Retrieval”, 2026.**  
https://arxiv.org/abs/2606.19682

Vortex, built for AI Challenge HCMC 2025, combines multimodal metadata and uses Reciprocal Rank Fusion across visual encoders. This supports using rank-based fusion when score scales differ.

Decision: **weighted RRF, not raw-score addition**.

## 6. Video-RAG — auxiliary OCR/ASR/object information

**Luo et al., “Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension”, 2024/2025.**  
https://arxiv.org/abs/2411.13093

Video-RAG extracts OCR, ASR and object information as visually aligned auxiliary text and retrieves only relevant evidence instead of repeatedly processing raw video.

Decision: **all OCR/ASR/caption generation is offline; KIS query-time work is only indexed retrieval**.

## 7. Qwen3-VL Embedding/Reranker — evaluated, not forced

Official repository: https://github.com/QwenLM/Qwen3-VL-Embedding

The released family includes multimodal embedding and reranker variants, including 2B models. A cross-encoder-style reranker is attractive for fine details but adds a large model and candidate image loading to the live path.

Decision: **do not bundle it into the default runtime without local frame-level ablation**. If later tested, constrain it to a tiny Top-10/20 set with a hard timeout and deterministic fallback. This project intentionally prefers a fast correct base result over an unvalidated heavy reranker.

## 8. Video Browser Showdown — UI/latency is part of retrieval quality

**Rossetto et al., “Results of the 2025 Video Browser Showdown”, 2025.**  
https://arxiv.org/abs/2509.12000

VBS is an interactive retrieval competition, so operator workflow and response latency matter alongside offline embedding quality.

Decision: **models stay warm, first results are viewable in a dense KIS UI, exact frame IDs are visible/copyable, and neighbor inspection is one click**.

## Explicitly rejected from the default KIS path

- **DANTE / TRAKE temporal event alignment:** solves a different multi-event ordering problem.
- **Agent frameworks / iterative autonomous loops:** unnecessary latency and failure surface for single KIS queries.
- **Corpus-wide online VLM/OCR/ASR/captioning:** incompatible with a live competition budget.
- **Hard object filtering:** detector errors can irreversibly discard the correct frame.
- **Blind raw-score summation:** modalities are not calibrated to the same scale.
- **Qwen3-VL 2B/8B reranking by default:** promising, but unvalidated on the current hardware/GT and too expensive to call “best” without measurements.

## Acceptance rule

Prepared PE/OCR/ASR/object branches are available in `competition`, but routing and operator modes control their use. A branch should remain enabled by default only if **exact-video + accepted-frame R@1/5/20/50/100** and p95 measurements on the real local data justify its latency, memory and failure risk.
