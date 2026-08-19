# AIC2026 - Task 1.2 (Visual Q&A) - Setup chạy LOCAL trên máy MSI Katana RTX 4060 8GB

Bộ này thay thế phần Phase 1 (Retrieval) + Phase 2 (VQA) mà trước đây bạn test trên Colab.
Theo đúng SPEC.md: Phase 0 (ingest video → keyframes/objects/CLIP features) chạy trên Colab,
còn Phase 1 + Phase 2 (LLM query parser, retrieval, VQA) chạy LOCAL — không phụ thuộc quota
Colab, không tranh GPU T4 dùng chung, không sợ bị ngắt session giữa chừng.

## 1. Cài môi trường Anaconda

Có, bạn cần 1 conda environment riêng cho việc này. Dùng **Python 3.10** (tương thích tốt
nhất với torch/transformers/bitsandbytes/faiss ở thời điểm hiện tại):

```powershell
conda create -n aic2026 python=3.10 -y
conda activate aic2026
```

## 2. Cài PyTorch đúng bản CUDA (làm TRƯỚC, riêng khỏi requirements-local.txt)

Chạy `nvidia-smi` trong PowerShell, xem dòng "CUDA Version" ở góc trên bên phải để biết driver
hỗ trợ CUDA bản mấy, rồi chọn dòng lệnh cài phù hợp (RTX 4060 dùng driver mới thường hỗ trợ
CUDA 12.1 trở lên — nếu không chắc, cứ thử cu121 trước):

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Kiểm tra lại sau khi cài:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Phải in ra `True` và tên card `... RTX 4060 ...` — nếu `False` nghĩa là bản torch không khớp
CUDA driver, cần đổi lại `--index-url` (thử `cu124` hoặc bản khác theo trang
https://pytorch.org/get-started/locally/).

## 3. Cài các thư viện còn lại

```powershell
pip install -r requirements-local.txt
```

**Lưu ý về `bitsandbytes` trên Windows:** thư viện này vốn phát triển cho Linux trước, các bản
gần đây (>=0.43) đã có wheel build sẵn cho Windows nên thường cài thẳng bằng `pip install` là
chạy được. Nếu vẫn báo lỗi cài đặt/`CUDA setup failed` khi bạn thử load `VQAReasoner`, thay vì
vật lộn thêm trên Windows, cài **WSL2 + Ubuntu** (Microsoft Store) rồi lặp lại đúng các bước 1-3
ở trong đó — WSL2 dùng chung GPU với Windows qua driver NVIDIA, chạy ổn định hơn hẳn cho các
thư viện gốc Linux như `bitsandbytes`, `flash-attn`, v.v.

## 4. Cài Ollama (chạy CPU-only để dành VRAM cho VQA — theo đúng SPEC)

Tải app Windows tại https://ollama.com/download, cài xong app sẽ tự chạy nền (không cần
`ollama serve &` như trên Colab/Linux).

**Ép Ollama chạy CPU, không chiếm VRAM của RTX 4060** (quan trọng — nếu bỏ qua bước này, Ollama
sẽ tự động dùng GPU cho LLM, tranh VRAM với Qwen2-VL và dễ tràn bộ nhớ 8GB):

Mở PowerShell **với quyền Administrator**, chạy:
```powershell
setx OLLAMA_NUM_GPU 0 /M
```
Sau đó khởi động lại app Ollama (thoát hẳn ở khay hệ thống rồi mở lại) để biến môi trường có
hiệu lực.

Pull model (chạy trong PowerShell thường, không cần admin):
```powershell
ollama pull qwen2.5:7b
```
Nếu muốn test nhanh luồng code trước khi tải bản 7b đầy đủ, có thể tạm pull bản nhỏ hơn:
```powershell
ollama pull qwen2.5:1.5b
```
rồi đổi tạm `OLLAMA_MODEL_NAME` trong `aic_pipeline.py` sang `"qwen2.5:1.5b"`, test xong đổi lại.

Kiểm tra: `ollama list` phải thấy model đã tải trong danh sách.

## 5. Đồng bộ dữ liệu Phase 0 từ Google Drive về máy

Phase 0 (chạy trên Colab) đã xuất ra Drive các thư mục: `Keyframes/`, `objects/`,
`clip-features/`, `map-keyframes/`. Tải các thư mục này về máy (qua Google Drive Desktop app,
hoặc web rồi giải nén), sắp xếp theo đúng cấu trúc mà `aic_pipeline.py` và 2 notebook mong đợi:

```
D:\AIC2026\Processed\
    Keyframes\<video_id>\0000.jpg, 0001.jpg, ...
    objects\<video_id>\0000.json, 0001.json, ...
    clip-features\<video_id>.npy
    map-keyframes\<video_id>.csv
    index\                      <- sẽ được tạo tự động khi chạy Phase1_Retrieval.ipynb

D:\AIC2026\media-info\<video_id>.json   <- metadata YouTube (dùng cho BM25)
```

Nếu bạn để ở đường dẫn khác, sửa lại biến `PROCESSED_DIR` / `MEDIA_INFO_DIR` ở cell đầu tiên
của `Phase1_Retrieval.ipynb`.

## 6. Thứ tự chạy

1. Mở VSCode hoặc Jupyter Lab trong môi trường conda `aic2026` (chọn đúng kernel).
2. Chạy `Phase1_Retrieval.ipynb` từ trên xuống — cell đầu tiên là cấu hình đường dẫn, sau đó
   build FAISS/BM25/Object index, rồi test `parse_query` (cần Ollama đã pull xong model) và
   `HybridRetriever`.
3. Chạy `Phase2_VQA_Pipeline.ipynb` từ trên xuống — dùng lại index đã build ở bước 2, load
   `VQAReasoner` (Qwen2-VL-2B 4-bit), chạy thử `run_pipeline` cho 1 câu hỏi mẫu, xuất
   `submission.csv`.

Cả 2 notebook đều `import aic_pipeline` — giữ 3 file (`aic_pipeline.py`,
`Phase1_Retrieval.ipynb`, `Phase2_VQA_Pipeline.ipynb`) trong cùng 1 thư mục.
