import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
import altair as alt
import time
import numpy as np
import torch
import importlib
import torchxrayvision as xrv

st.set_page_config(
    page_title="CXR Analysis System",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------
# 模型加载函数
# ------------------------------
def load_model(module_name, func_name):
    try:
        mod = importlib.import_module(f"models.{module_name}")
        return True, None, getattr(mod, func_name)
    except Exception as e:
        return False, str(e), None

cls_ok, cls_err, run_chexpert_classification = load_model("classifier", "run_chexpert_classification")
ground_ok, ground_err, run_visual_grounding = load_model("grounding", "run_visual_grounding")
rgrg_ok, rgrg_err, generate_report_rgrg = load_model("report_rgrg", "generate_report_rgrg")
qwenvl_ok, qwenvl_err, generate_report_qwenvl = load_model("report_qwenvl", "generate_report_qwenvl")
vqa_ok, vqa_err, ask_vqa_question = load_model("vqa", "ask_vqa_question")

# ------------------------------
# 页面样式
# ------------------------------
st.markdown("""
<style>
    .main {background-color: #f7f8fa; font-family: "Segoe UI", sans-serif;}
    .stButton>button {background-color: #1976d2; color: white; border-radius: 8px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center'>🩻 CXR Intelligent Analysis System</h1>", unsafe_allow_html=True)
st.caption("Upload a chest X-ray and interact with AI-powered diagnostic tools")

# ------------------------------
# 侧边栏上传
# ------------------------------
with st.sidebar:
    st.header("📤 Upload CXR Image")
    uploaded_file = st.file_uploader("Choose a CXR image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded CXR", use_container_width=True)
    else:
        image = None
        st.info("Please upload an image to enable analysis tools.")

    st.header("⚠️ Model Status")
    if not cls_ok: st.error(f"Classifier error: {cls_err}")
    if not ground_ok: st.error(f"Grounding error: {ground_err}")
    if not rgrg_ok: st.error(f"RGRG error: {rgrg_err}")
    if not qwenvl_ok: st.error(f"Qwen-VL error: {qwenvl_err}")
    if not vqa_ok: st.error(f"VQA not available: {vqa_err}")

# ------------------------------
# 主界面
# ------------------------------
if image:
    tab1, tab2, tab3, tab4 = st.tabs([
        "🫀 Classification",
        "📍 Visual Grounding",
        "📝 Report Generation",
        "❓ Visual QA"
    ])

    # --------------------------
    # Classification 
    # --------------------------
    with tab1:
        with st.expander("CheXpert 14-Class Classification", expanded=True):
            if st.button("🔍 Run Classification", key="cls_btn"):
                if not cls_ok:
                    st.error(f"Model not available: {cls_err}")
                else:
                    start_time = time.time()
                    with st.spinner("Running classification..."):
                        try:
                            # 直接传 PIL Image，模型内部处理 tensor
                            img_copy = image.copy()
                            result = run_chexpert_classification(img_copy)

                            elapsed = time.time() - start_time
                            st.success(f"✅ Classification completed in {elapsed:.2f}s")

                            df = pd.DataFrame(result.items(), columns=["Finding", "Confidence"])
                            df = df.sort_values("Confidence", ascending=False)
                            chart = alt.Chart(df).mark_bar().encode(
                                x='Confidence',
                                y=alt.Y('Finding', sort='-x')
                            )
                            st.altair_chart(chart, use_container_width=True)

                        except Exception as e:
                            st.error(f"❌ Classification error: {e}")
                        finally:
                            torch.cuda.empty_cache()

    # --------------------------
    # Visual Grounding 
    # --------------------------
    with tab2:
        with st.expander("Visual Grounding: Locate Findings", expanded=True):
            finding_options = [
                "Cardiomegaly","Lung Opacity","Lung Lesion","Edema","Consolidation",
                "Pneumonia","Atelectasis","Pneumothorax","Effusion","Pleural Other",
                "Fracture","Support Devices","Enlarged Cardiomediastinum",
            ]
            selected_finding = st.selectbox("Select finding to localize", finding_options)

            display_mode = st.radio("Display Mode", ["Overlay on Original", "Heatmap Only"])
            alpha = st.slider("Heatmap Transparency", 0.1, 1.0, 0.5, 0.05)
            max_output_size = st.slider("Max Output Image Size (px)", 256, 1024, 512, 64)

            if st.button("📌 Highlight Finding", key="ground_btn"):
                if not ground_ok:
                    st.error(f"Model not available: {ground_err}")
                else:
                    start_time = time.time()
                    with st.spinner("Running visual grounding..."):
                        try:
                            result = run_visual_grounding(image.copy(), selected_finding)

                            heatmap = result.get("heatmap")
                            scale = min(max_output_size / image.width, max_output_size / image.height, 1.0)
                            new_size = (int(image.width * scale), int(image.height * scale))
                            img_resized = image.copy().resize(new_size)

                            import matplotlib.pyplot as plt
                            import matplotlib.cm as cm
                            import io

                            fig, ax = plt.subplots(figsize=(6, 6))

                            if display_mode == "Overlay on Original":
                                ax.imshow(img_resized, cmap='gray')

                            if heatmap is not None:
                                # 归一化并重设尺寸
                                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
                                heatmap_resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(new_size)
                                heatmap_resized = np.array(heatmap_resized) / 255.0

                                im = ax.imshow(heatmap_resized, cmap='plasma', alpha=alpha)
                                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                                cbar.set_label('Activation Intensity', rotation=270, labelpad=15)

                            # 绘制 bbox
                            x1, y1, x2, y2 = result["data"]
                            x1, y1, x2, y2 = int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)
                            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, edgecolor='red', facecolor='none', linewidth=2)
                            ax.add_patch(rect)
                            ax.text(x1, y1-10, selected_finding, color='red', fontsize=12, weight='bold')

                            ax.axis('off')
                            plt.tight_layout()

                            # 安全地保存并加载图像
                            buf = io.BytesIO()
                            plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
                            buf.seek(0)
                            overlay_img = Image.open(buf).copy()  # ✅ 拷贝到内存，防止 closed file 错误
                            buf.close()
                            plt.close(fig)

                            elapsed = time.time() - start_time
                            st.success(f"✅ Localized '{selected_finding}' in {elapsed:.2f}s")

                            # ✅ 控制展示大小，不再使用 use_column_width
                            st.image(
                                overlay_img,
                                caption=f"{display_mode} for {selected_finding}",
                                width=int(max_output_size * 0.9)  # 显示宽度跟随 slider
                            )

                        finally:
                            torch.cuda.empty_cache()


    # --------------------------
    # Report Generation
    # --------------------------
    with tab3:
        with st.expander("Automated Radiology Report", expanded=True):
            report_method = st.selectbox("Select method:", ["RGRG (Supervised)", "Qwen-VL (Foundation Model)"])
            if st.button("📄 Generate Report", key="report_btn"):
                model_ok = (rgrg_ok if "RGRG" in report_method else qwenvl_ok)
                model_func = (generate_report_rgrg if "RGRG" in report_method else generate_report_qwenvl)
                if not model_ok:
                    st.error("Model not available")
                else:
                    start_time = time.time()
                    with st.spinner("Generating report..."):
                        try:
                            report = model_func(image)
                            elapsed = time.time() - start_time
                            st.success(f"✅ Generated by {report_method} in {elapsed:.2f}s")
                            st.text_area("Report", report, height=250)
                        except Exception as e:
                            st.error(f"❌ Error: {e}")

    # --------------------------
    # VQA
    # --------------------------
    with tab4:
        with st.expander("Ask Questions About the CXR", expanded=True):
            if "vqa_history" not in st.session_state:
                st.session_state.vqa_history = []
            q = st.text_input("Enter your question:")
            if st.button("💬 Ask", key="vqa_btn") and q.strip():
                if not vqa_ok:
                    st.error(f"VQA not available: {vqa_err}")
                else:
                    start_time = time.time()
                    with st.spinner("Running VQA..."):
                        try:
                            ans = ask_vqa_question(image, q)
                            elapsed = time.time() - start_time
                            st.success(f"✅ Answer received in {elapsed:.2f}s")
                            st.session_state.vqa_history.append((q, ans))
                        except Exception as e:
                            st.error(f"❌ VQA Error: {e}")

            for ques, ans in reversed(st.session_state.vqa_history):
                with st.expander(f"Q: {ques}", expanded=False):
                    st.markdown(f"**Answer:** {ans}")
