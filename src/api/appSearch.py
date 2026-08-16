import os
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Search API")

# cấu hình đường dẫn thư mục dữ liệu local
DATA_ROOT = Path(r"C:\Users\ZenBook\OneDrive\Desktop\KEYFRAMES\Keyframes_L21")

# định nghĩa cấu trúc dữ liệu gửi lên (Request Body)
class SearchRequest(BaseModel):
    query_type: str            # "Textual KIS", "Q&A", hoặc "TRAKE"
    text: str                  # Mô tả sự kiện
    question: Optional[str] = "" # Câu hỏi (nếu là Q&A)
    top_k: Optional[int] = 8    # Số lượng kết quả muốn lấy

# định nghĩa cấu trúc dữ liệu trả về (Response Body)
class SearchResultItem(BaseModel):
    video_id: str
    frame_id: int
    image_path: str
    score: float
    answer: Optional[str] = None

class SearchResponse(BaseModel):
    status: str
    message: str
    results: List[SearchResultItem]

# GIẢ LẬP HÀM AI BACKEND (thay thế đoạn này)
def mock_ai_search(query_type: str, text: str, question: str, top_k: int):
    """
    Hàm này giả lập kết quả từ Model AI (CLIP / Vector Search).
    cung cấp hàm/model thực tế để trả về list (video_id, frame_id, score).
    """
    # Demo trả về một số frame giả định từ thư mục L21_V001
    mock_data = [
        {"video_id": "L21_V001", "frame_id": 1, "score": 0.95, "answer": "Màu xanh" if query_type == "Q&A" else None},
        {"video_id": "L21_V001", "frame_id": 5, "score": 0.88, "answer": "Màu xanh" if query_type == "Q&A" else None},
        {"video_id": "L21_V001", "frame_id": 12, "score": 0.82, "answer": "Màu xanh" if query_type == "Q&A" else None},
        {"video_id": "L21_V002", "frame_id": 3, "score": 0.79, "answer": "Màu đỏ" if query_type == "Q&A" else None},
    ]
    return mock_data[:top_k]

# endpoint nhận Query & Trả kết quả
@app.post("/api/search", response_model=SearchResponse)
def search_endpoint(request: SearchRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Mô tả truy vấn không được để trống")
    
    # gọi Backend/Model AI để tìm kiếm
    ai_results = mock_ai_search(
        query_type=request.query_type,
        text=request.text,
        question=request.question,
        top_k=request.top_k
    )
    
    # chuyển đổi (video_id, frame_id) thành đường dẫn file ảnh thực tế trên máy
    formatted_results = []
    keyframes_dir = DATA_ROOT / "keyframes" if (DATA_ROOT / "keyframes").exists() else DATA_ROOT
    
    for item in ai_results:
        video_id = item["video_id"]
        frame_id = item["frame_id"]
        
        # định dạng tên file frame_id
        frame_filename = f"{frame_id:03d}.jpg" 
        
        # tìm đường dẫn file ảnh
        img_path = keyframes_dir / video_id / frame_filename
        
        # nếu đường dẫn không tồn tại, tìm thử file jpg bất kỳ trong folder đó làm fallback
        if not img_path.exists():
            folder_path = keyframes_dir / video_id
            if folder_path.exists():
                jpgs = list(folder_path.glob("*.jpg"))
                if jpgs:
                    img_path = jpgs[0]

        formatted_results.append(SearchResultItem(
            video_id=video_id,
            frame_id=frame_id,
            image_path=str(img_path),
            score=item["score"],
            answer=item.get("answer")
        ))
        
    return SearchResponse(
        status="success",
        message=f"Đã xử lý truy vấn dạng [{request.query_type}] thành công.",
        results=formatted_results
    )

if __name__ == "__main__":
    import uvicorn
    # chạy API server tại port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)