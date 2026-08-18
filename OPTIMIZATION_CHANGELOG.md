# AIC2026 Optimization Changelog — ASR + PE-Core + Competition UI

Build date: 2026-08-18

This source patch is intentionally code-only. It does **not** regenerate or bundle the user's large SigLIP2, OCR, ASR, object, keyframe, video, or PE-Core data.

## 1. Critical correctness fixes

### PE-Core canonical alignment

Added `scripts/import_pecore_index.py`.

- consumes the existing `data/pecore/pecore_features.npy` + `pecore_metadata.jsonl`;
- expects `PE-Core-L14-336`, 1024-D;
- validates feature rows/dimension, metadata row counts, duplicate keys, missing keys and extra keys;
- compares canonical identity using normalized `(video_id,keyframe_id)`;
- **never assumes raw PE row i == SigLIP row i**;
- safely reorders into canonical SigLIP row order with an NPY memmap when needed;
- copies instead of moving/modifying the durable raw PE artifact when already aligned;
- records the alignment report in `data/index_pe_core/model_info.json`;
- runtime refuses an unverified/incomplete prepared PE index.

### ASR timestamp integration

`build_kis_text_index.py` is now schema v5.

- recognizes the actual segment fields `start_sec` and `end_sec`;
- maps a segment to the nearest canonical keyframe using its midpoint;
- preserves `timestamp_seconds`, `start_sec`, `end_sec` for Q&A/operator evidence;
- fixes the previous behavior where segment ASR with no keyframe ID could fall back to a representative middle frame instead of its actual time.

`AuxiliaryTextIndex` keeps one read-only SQLite connection per worker thread instead of opening a new connection for every FTS call.

## 2. Dense visual search hot-path optimization

Added `src/retrieval/dense_search.py` with `DenseSearchMatrix`.

The old runtime repeatedly cast the whole fp16 feature bank to fp32 in chunks on every search. The new exact-search backend can materialize the normalized bank **once** into contiguous fp32 RAM, then reuse it for every query.

Backends:

- `auto`: choose safe resident fp32 RAM when available;
- `ram`: force resident exact search;
- `mmap`: low-memory exact fallback;
- `cuda`: explicit fp16 CUDA exact search/top-k with VRAM safety reserve.

No ANN is forced. Ranking remains exhaustive inner-product search for the default RAM/MMAP paths.

A synthetic implementation microbenchmark in the build container (50,000 x 512 fp16 vectors; **not the user's machine/data**) measured:

- legacy-like repeated chunk cast: ~120.87 ms/query;
- resident fp32 exact matrix: ~2.58 ms/query;
- ~46.9x microbenchmark speedup.

This number is only an implementation sanity benchmark. Real 177,321-frame latency must be measured on the competition laptop with the included benchmark scripts.

## 3. SigLIP2 runtime

`src/retrieval/siglip.py` now:

- creates the model on CPU first;
- removes the unused vision tower before moving the text encoder to GPU;
- keeps the text encoder persistent;
- uses bounded LRU text-embedding cache;
- batches branch text embeddings;
- uses the shared exact-search matrix;
- exposes image-to-image retrieval directly from a precomputed row vector;
- exposes runtime/search-backend diagnostics.

## 4. PE-Core runtime

`src/tasks/kis/pe_backend.py` now:

- consumes only the verified prepared index;
- defaults to `PE-Core-L14-336`;
- lazily loads the official PE text encoder;
- drops the unused vision tower when supported;
- falls back to CPU if CUDA text-encoder loading fails;
- caches normalized query embeddings;
- supports text-to-image and indexed image-to-image retrieval;
- supports `PE_SEARCH_BACKEND=auto|ram|mmap|cuda`.

Added `scripts/install_pecore_runtime.py` to install Meta's official `perception_models` runtime without regenerating the PE image bank.

## 5. KIS fast / auto / rescue modes

The live KIS path now has explicit tactics:

- `FAST`: SigLIP2 only. Vietnamese queries use multilingual SigLIP directly and **skip the network translation API**.
- `AUTO`: SigLIP2 + PE-Core plus query-routed OCR/ASR/object evidence.
- `DUAL`: force both visual backbones.
- `PE`: PE-Core-only semantic rescue.

The operator can switch modes without restarting the server.

The compact live-UI search payload avoids mapping/enriching multiple 2,000-row debug lists. Large debug/evaluation payloads remain available when explicitly requested.

Added a bounded process-local result cache for repeated identical live searches. The latency benchmark explicitly disables this cache so raw warm-search timing is not contaminated by cache hits.

## 6. Sparse object index

Added `scripts/build_object_postings.py`.

Instead of scanning ~2.45M detector rows for every object-aware query, it builds compact class -> canonical-frame postings with per-frame max confidence and count.

`ObjectRetrievalBranch` uses the posting slice when available and retains the old detector-array path as a safe fallback.

Object evidence remains a soft/routed rank source, never a hard filter.

## 7. TRAKE speed path

- Event retrieval batches unique rewrite text encodings and reuses the shared exact score matrix.
- Global SigLIP rescue no longer repeats a separate full fp16->fp32 corpus cast.
- Unique-video rescue uses bounded top-frame selection and expands only if duplicate videos prevent enough unique candidates; it does not full-sort all 177,321 scores by default.
- KIS and TRAKE share one `RetrievalEngine` and shared optional PE/text/object runtimes.
- `FAST` TRAKE skips VLM verification; `DEEP` keeps optional Top-N VLM verification.

## 8. Q&A / VQA evidence workstation

Added `src/tasks/qa/pipeline.py` and `/qa` UI.

- evidence search is local first;
- reuses warm KIS visual retrieval;
- searches local ASR and OCR evidence independently;
- keeps ASR timestamp provenance;
- the paid/remote multimodal answer is **operator-triggered only**;
- answer prompt requires using supplied evidence and reporting insufficient evidence instead of guessing.

## 9. Competition UI

KIS UI was redesigned around fast visual inspection.

Hard requirement implemented:

- single click selects a frame;
- **double-click a result opens the full/highest-available keyframe**;
- opening the viewer never starts another text search;
- zoom up to 8x;
- drag-to-pan;
- mouse-wheel zoom;
- previous/next result;
- `Esc` closes;
- `S` launches image-to-image similarity from the selected frame;
- neighboring-frame/context browsing;
- video preview;
- candidate pinning;
- one-result-per-video operator toggle;
- dense grid controls;
- keyboard-first workflow.

The UI media resolver reuses the already-warm KIS canonical metadata/mapping instead of reparsing another 177,321-row metadata JSONL on the first thumbnail/full-image request.

Stale/background KIS jobs cannot overwrite the currently visible newer search tab.

TRAKE result/event images and Q&A visual evidence also support full-image double-click inspection.

## 10. One-time preparation / validation

Added `scripts/prepare_competition_runtime.py`.

It:

1. validates raw ASR JSONL structure/timestamps;
2. validates/imports/reorders PE safely;
3. rebuilds text index schema v5;
4. builds object postings;
5. runs final data/index validation.

It does not regenerate ASR or PE embeddings.

## 11. Benchmark tooling

Added/updated:

- `scripts/benchmark_dense_search.py`
- `scripts/benchmark_kis_latency.py`
- `scripts/eval_kis.py --search-mode ...`

The latency benchmark reports initialization plus per-stage mean/p50/p95/max and disables the live result cache for honest steady-state measurements.

## 12. Validation performed on the uploaded code-only project

Final source checks are recorded in `FINAL_OPTIMIZATION_REPORT.md`.

Important limitation: the uploaded ZIP intentionally excluded the large real data files, so this build environment cannot truthfully report the user's real 177,321-frame p50/p95 or Recall@K after integration. The patch therefore includes the exact validation/benchmark commands to run locally against the real data instead of fabricating numbers.
