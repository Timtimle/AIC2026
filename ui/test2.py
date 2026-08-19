import os
import random
from pathlib import Path
import gradio as gr
import requests

API_URL = "http://localhost:8000/api/search"

def search_events(query_type, text_query, question_text, root_dir, num_samples):
    # payload gửi API backend
    payload = {
        "query_type": query_type,
        "text": text_query,
        "question": question_text
    }
    
    # xử lý đường dẫn đến thư mục gốc Keyframes
    base_path = Path(root_dir.strip())
    
    # tự động trỏ vào thư mục con 'keyframes' nếu có
    keyframes_path = base_path / "keyframes" if (base_path / "keyframes").exists() else base_path
    
    sample_images = []
    
    if keyframes_path.exists():
        # Tìm thư mục con dạng L21_V001, L21_V002...
        all_jpg_files = list(keyframes_path.rglob("*.jpg")) + list(keyframes_path.rglob("*.JPG"))
        
        # Chọn ngẫu nhiên số lượng ảnh theo num_samples
        # Placeholder cho model
        if all_jpg_files:
            k = min(int(num_samples), len(all_jpg_files))
            random_selected = random.sample(all_jpg_files, k)
            sample_images = [str(p) for p in random_selected]

    result_text = (
        f"Đã tìm kiếm cho dạng [{query_type}]: {text_query}\n"
        f"Trích xuất {len(sample_images)} keyframes"
    )
    
    return result_text, sample_images

with gr.Blocks(title="Search") as demo:
    gr.Markdown("")
    
    # cấu hình thư mục dữ liệu
    with gr.Accordion(" Cấu hình đường dẫn dữ liệu Local", open=True):
        with gr.Row():
            keyframe_dir_input = gr.Textbox(
                label="Thư mục gốc Keyframes",
                value=r"C:\Users\ZenBook\OneDrive\Desktop\KEYFRAMES",
                info="Chỉ cần nhập thư mục gốc"
            )
            num_samples_input = gr.Slider(
                minimum=1, 
                maximum=30, 
                value=8, 
                step=1, 
                label="Số lượng ảnh"
            )
    
    with gr.Row():
        with gr.Column(scale=1):
            query_type = gr.Dropdown(
                choices=["Textual KIS", "Q&A", "TRAKE"], 
                value="Textual KIS", 
                label="Loại truy vấn"
            )
            text_query = gr.Textbox(label="Mô tả truy vấn (Text/Events)", lines=3)
            question_text = gr.Textbox(label="Câu hỏi (Q&A)", lines=2)
            btn_search = gr.Button("Tìm kiếm", variant="primary")
            
        with gr.Column(scale=2):
            status_output = gr.Textbox(label="Trạng thái & Kết quả", lines=3)
            gallery_output = gr.Gallery(
                label="Ảnh Keyframes", 
                columns=4, 
                height="auto",
                object_fit="contain"
            )

    # sự kiện click
    btn_search.click(
        fn=search_events, 
        inputs=[
            query_type, 
            text_query, 
            question_text, 
            keyframe_dir_input, 
            num_samples_input
        ], 
        outputs=[status_output, gallery_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        allowed_paths=[r"C:\Users\ZenBook\OneDrive\Desktop\KEYFRAMES", r"C:\\"]
    )