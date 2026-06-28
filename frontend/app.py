"""Streamlit 深色模式花卉识别前端。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
sys.path.append(str(Path(__file__).resolve().parents[1]))
from inference.predict import FlowerPredictor
from utils.config import DISPLAY_NAMES, LOGS_DIR
from utils.gradcam import make_gradcam
from utils.storage import authenticate, recent_history, save_history
from utils.visualization import probability_chart

st.set_page_config(page_title="花卉识别 AI", page_icon="🌸", layout="wide")
st.markdown("""<style>.stApp{background:#10131c;color:#f3f4f6}.hero{padding:1rem 0 2rem;text-align:center}.stButton>button{background:#7c3aed;color:white;border:0;border-radius:8px;width:100%}</style>""", unsafe_allow_html=True)

@st.cache_resource
def get_predictor() -> FlowerPredictor: return FlowerPredictor()

def login() -> bool:
    if st.session_state.get("user"): return True
    with st.sidebar:
        st.subheader("登录（本地演示）")
        username = st.text_input("用户名"); password = st.text_input("密码", type="password")
        if st.button("登录 / 注册") and username and password:
            if authenticate(username, password): st.session_state.user = username; st.rerun()
            else: st.error("密码不正确")
    st.info("请先在左侧登录。首次用户名会自动注册到 SQLite。"); return False

def main() -> None:
    st.markdown("<div class='hero'><h1>🌸 花卉识别系统</h1><p>MobileNetV2 · Grad-CAM · 五类花卉智能识别</p></div>", unsafe_allow_html=True)
    if not login(): return
    try: predictor = get_predictor()
    except Exception as exc: st.error(f"模型不可用：{exc}"); return
    left, right = st.columns([1.2, 1])
    with left:
        uploaded = st.file_uploader("拖拽或选择花卉图片", type=["jpg", "jpeg", "png"])
        if uploaded: st.image(uploaded, caption=uploaded.name, use_container_width=True)
    with right:
        st.subheader("识别结果")
        if uploaded and st.button("开始识别"):
            image = predictor.load_image(uploaded.getvalue()); result = predictor.predict_array(image)
            save_history(uploaded.name, result["prediction"], result["confidence"])
            st.success(result["prediction"]); st.metric("置信度", f"{result['confidence']:.2%}")
            st.dataframe(pd.DataFrame(result["top3"]), use_container_width=True, hide_index=True)
            st.pyplot(probability_chart(np.array(result["probabilities"]), DISPLAY_NAMES), clear_figure=True)
            path = LOGS_DIR / "gradcam" / f"{Path(uploaded.name).stem}_gradcam.jpg"
            st.image(make_gradcam(predictor.model, image, path), caption="Grad-CAM：模型关注区域", use_container_width=True)
    st.divider(); st.subheader("最近识别记录")
    rows = recent_history()
    if rows: st.dataframe(pd.DataFrame(rows, columns=["时间", "文件", "预测", "置信度"]), use_container_width=True, hide_index=True)

if __name__ == "__main__": main()
