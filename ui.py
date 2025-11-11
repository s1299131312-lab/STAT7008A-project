import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="CXR Analysis System",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_model_safely():
    try:
        from models.classifier import run_chexpert_classification
        return True, None, run_chexpert_classification
    except Exception as e:
        return False, str(e), None

def load_grounding():
    try:
        from models.grounding import run_visual_grounding
        return True, None, run_visual_grounding
    except Exception as e:
        return False, str(e), None

def load_report_rgrg():
    try:
        from models.report_rgrg import generate_report_rgrg
        return True, None, generate_report_rgrg
    except Exception as e:
        return False, str(e), None

def load_report_qwenvl():
    try:
        from models.report_qwenvl import generate_report_qwenvl
        return True, None, generate_report_qwenvl
    except Exception as e:
        return False, str(e), None

def load_vqa():
    try:
        from models.vqa import ask_vqa_question
        return True, None, ask_vqa_question
    except Exception as e:
        return False, str(e), None
    
cls_ok, cls_err, run_chexpert_classification = load_model_safely()
ground_ok, ground_err, run_visual_grounding = load_grounding()
rgrg_ok, rgrg_err, generate_report_rgrg = load_report_rgrg()
qwenvl_ok, qwenvl_err, generate_report_qwenvl = load_report_qwenvl()
vqa_ok, vqa_err, ask_vqa_question = load_vqa()

st.markdown("""
<style>
    .main { background-color: #fafafa; }
    .stButton>button { 
        background-color: #4CAF50; 
        color: white; 
        border-radius: 8px; 
        font-weight: bold; 
    }
    .stSelectbox, .stTextInput { 
        background-color: white; 
        border: 1px solid #ddd; 
        border-radius: 6px; 
    }
</style>
""", unsafe_allow_html=True)

st.title("🩻 CXR Intelligent Analysis System")
st.caption("Upload a chest X-ray and interact with AI-powered diagnostic tools")

with st.sidebar:
    if not cls_ok:
        st.error(f"⚠️ Classifier error: {cls_err}")
    if not ground_ok:
        st.error(f"⚠️ Grounding error: {ground_err}")
    if not rgrg_ok:
        st.error(f"⚠️ RGRG error: {rgrg_err}")
    if not qwenvl_ok:
        st.error(f"⚠️ Qwen-VL error: {qwenvl_err}")
    if not vqa_ok:
        st.error(f"⚠️ VQA error: {vqa_err}")

    st.header("📤 Upload CXR Image")
    uploaded_file = st.file_uploader("Choose a CXR image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded CXR", use_column_width=True)
    else:
        image = None
        st.info("Please upload an image to enable analysis tools.")

if image is None:
    st.warning("👈 Upload an image from the sidebar to get started.")
else:
    tab1, tab2, tab3, tab4 = st.tabs([
        "🫀 Classification (CheXpert)",
        "📍 Visual Grounding",
        "📝 Report Generation",
        "❓ Visual QA (VQA)"
    ])

    with tab1:
        st.subheader("CheXpert 14-Class Classification")
        if st.button("🔍 Run Classification", key="cls_btn"):
            if not cls_ok:
                st.error(f"Model not available: {cls_err}")
            else:
                try:
                    result = run_chexpert_classification(image)
                    st.success("✅ Classification completed!")
                    sorted_items = sorted(result.items(), key=lambda x: x[1], reverse=True)
                    for label, score in sorted_items:
                        st.progress(score, text=f"{label}: {score:.3f}")
                except Exception as e:
                    st.error(f"❌ Classification error: {e}")

    with tab2:
        st.subheader("Visual Grounding: Locate Findings")
        finding_options = [
            "Cardiomegaly",
            "Lung Opacity",
            "Lung Lesion",
            "Edema",
            "Consolidation",
            "Pneumonia",
            "Atelectasis",
            "Pneumothorax",
            "Effusion",
            "Pleural Other",
            "Fracture",
            "Support Devices",
            "Enlarged Cardiomediastinum",
            ]
        selected_finding = st.selectbox("Select finding to localize", finding_options)
        if st.button("📌 Highlight Finding", key="ground_btn"):
            if not ground_ok:
                st.error(f"Model not available: {ground_err}")
            else:
                try:
                    result = run_visual_grounding(image, selected_finding)
                    from PIL import ImageDraw
                    img_with_bbox = image.copy()
                    draw = ImageDraw.Draw(img_with_bbox)
                    x1, y1, x2, y2 = result["data"]
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                    st.success(f"✅ Localized '{selected_finding}'!")
                    st.image(img_with_bbox, caption=f"Bounding box for {selected_finding}", use_column_width=True)     
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    st.info("sorry")

    with tab3:
        st.subheader("Automated Radiology Report")
        report_method = st.selectbox(
            "Select method:",
            ["RGRG (Supervised)", "Qwen-VL (Foundation Model)"]
        )
        if st.button("📄 Generate Report", key="report_btn"):
            if ("RGRG" in report_method and not rgrg_ok) or ("Qwen-VL" in report_method and not qwenvl_ok):
                err = rgrg_err if "RGRG" in report_method else qwenvl_err
                st.error(f"Model not available: {err}")
            else:
                try:
                    if "RGRG" in report_method:
                        report = generate_report_rgrg(image)
                        name = "RGRG"
                    else:
                        report = generate_report_qwenvl(image)
                        name = "Qwen-VL"
                    st.success(f"✅ Generated by **{name}**!")
                    st.text_area("Report", report, height=250)
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    with tab4:
        st.subheader("Ask Questions About the CXR")
        q = st.text_input("Enter your question:")
        if st.button("💬 Ask", key="vqa_btn") and q.strip():
            if not vqa_ok:
                st.error(f"VQA not available: {vqa_err}")
            else:
                try:
                    ans = ask_vqa_question(image, q)
                    st.success("✅ Answer received!")
                    st.markdown(f"**Answer:** {ans}")
                except Exception as e:
                    st.error(f"❌ VQA Error: {e}")