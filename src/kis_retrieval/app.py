"""
Giao dien tim kiem truc quan - dung trong luc thi de nhap truy van va
lay nhanh video_id + frame_id can nop cho vong so tuyen (Textual KIS).

Chay:
    streamlit run app.py
"""

import streamlit as st

from search_engine import SearchEngine
from utils import format_timestamp
import config

st.set_page_config(page_title="KIS Search Engine", layout="wide")


@st.cache_resource
def get_engine():
    return SearchEngine()


st.title("Text-to-Video-Frame Search (Textual KIS)")

engine = get_engine()

query = st.text_input("Nhap mo ta su kien (tieng Viet hoac tieng Anh):", "")
top_k = st.slider("So ket qua hien thi", 5, 50, config.TOP_K_DEFAULT)

if query:
    results = engine.search(query, top_k=top_k)
    st.write(f"Tim thay {len(results)} ket qua cho: \"{query}\"")

    cols = st.columns(4)
    for i, r in enumerate(results):
        with cols[i % 4]:
            st.image(r["path"], use_container_width=True)
            st.markdown(
                f"**video_id:** `{r['video_id']}`  \n"
                f"**frame_id:** `{r['frame_id']}`  \n"
                f"**time:** {format_timestamp(r['timestamp_sec'])}  \n"
                f"**score:** {r['score']:.3f}"
            )
else:
    st.info("Nhap mo ta o tren de bat dau tim kiem.")
