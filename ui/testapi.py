from pathlib import Path
import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/api/search"

def search_via_api(query_type, text_query, question_text, top_k):
    # Tạo payload gửi tới FastAPI
    payload = {
        "query_type": query_type,
        "text": text_query,
        "question": question_text,
        "top_k": int(top_k)
    }
    
    try:
        # Gửi HTTP POST request tới API
        response = requests.post(API_URL, json=payload, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])
            
            # Trích xuất danh sách đường dẫn ảnh và văn bản hiển thị kết quả
            image_paths = []
            info_lines = []
            
            for item in results:
                image_paths.append(item["image_path"])
                ans_str = f" | Answer: {item['answer']}" if item.get('answer') else ""
                info_lines.append(f"• Video: {item['video_id']} | Frame: {item['frame_id']} | Score: {item['score']:.2f}{ans_str}")
            
            status_text = f" SUCCESS: {data['message']}\n\n" + "\n".join(info_lines)
            return status_text, image_paths
        else:
            return f" Lỗi API ({response.status_code}): {response.text}", []
            
    except requests.exceptions.ConnectionError:
        return " Không thể kết nối tới API Backend. Kiểm tra xem file app.py đã chạy chưa.", []

# --- DỰNG GIAO DIỆN GRADIO ---
with gr.Blocks(title="AIC Search UI") as demo:
    gr.Markdown("")
    
    with gr.Row():
        with gr.Column(scale=1):
            query_type = gr.Dropdown(
                choices=["Textual KIS", "Q&A", "TRAKE"], 
                value="Textual KIS", 
                label="Loại truy vấn"
            )
            text_query = gr.Textbox(label="Mô tả truy vấn (Text/Events)", lines=3)
            question_text = gr.Textbox(label="Câu hỏi (Dành cho Q&A)", lines=2)
            top_k_input = gr.Slider(minimum=1, maximum=20, value=8, step=1, label="Top-K Kết quả")
            btn_search = gr.Button("Tìm kiếm (Gửi API)", variant="primary")
            
        with gr.Column(scale=2):
            status_output = gr.Textbox(label="Kết quả trả về từ API", lines=6)
            gallery_output = gr.Gallery(
                label="Keyframes kết quả", 
                columns=4, 
                height="auto",
                object_fit="contain"
            )

    btn_search.click(
        fn=search_via_api, 
        inputs=[query_type, text_query, question_text, top_k_input], 
        outputs=[status_output, gallery_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        allowed_paths=[r"C:\Users\ZenBook\OneDrive\Desktop\KEYFRAMES"]
    )