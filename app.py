import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
from src.predictor import VisionFitPredictor

# Page Configuration
st.set_page_config(
    page_title="VisionFit AI | Smart Body Measurement",
    page_icon="📏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161b22 100%);
    }
    .metric-card {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        background-color: rgba(255, 255, 255, 0.08);
        border-color: #00d1ff;
    }
    .brand-title {
        font-family: 'Inter', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(#00d1ff, #0072ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .brand-subtitle {
        color: #8b949e;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #00d1ff 0%, #0072ff 100%);
        color: white;
        border: none;
        padding: 0.8rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 4px 15px rgba(0, 209, 255, 0.4);
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# Initialize Predictor
@st.cache_resource
def load_predictor():
    try:
        return VisionFitPredictor()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

predictor = load_predictor()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/body-posture.png", width=80)
    st.markdown("# VisionFit AI")
    st.markdown("---")
    st.info("Upload a full-body photo to get instant measurements and size recommendations.")
    
    st.markdown("### Settings")
    show_landmarks = st.toggle("Show Landmarks", value=True)
    
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("""
    1. Upload a front-facing photo
    2. AI detects 33 key body points
    3. Measurements are calculated in real-time
    4. Best-fit sizes recommended across brands
    """)

# Main Content
st.markdown('<h1 class="brand-title">VisionFit AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="brand-subtitle">Precision Body Measurement powered by Computer Vision</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Choose a photo...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        if st.button("🚀 Analyze Body"):
            with st.spinner("Processing with VisionFit AI..."):
                # Convert PIL to BGR for predictor
                img_array = np.array(image)
                bgr_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                result = predictor.predict(bgr_img)
                
                st.session_state['analysis_result'] = result
                st.success(f"Analysis complete in {result['inference_ms']}ms!")

with col2:
    if 'analysis_result' in st.session_state:
        result = st.session_state['analysis_result']
        
        st.markdown("### 📊 Measurement Results")
        
        # Display Measurements in a grid
        m_cols = st.columns(2)
        measurements = result['measurements']
        
        for i, (key, val) in enumerate(measurements.items()):
            col_idx = i % 2
            with m_cols[col_idx]:
                label = key.replace("_cm", "").replace("_", " ").title()
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.9rem; color: #8b949e;">{label}</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #00d1ff;">{val} cm</div>
                </div>
                <div style="margin-bottom: 10px;"></div>
                """, unsafe_allow_html=True)

        st.markdown("### 👕 Size Recommendations")
        sizes = result['sizes']
        
        size_df = {
            "Brand": list(sizes.keys()),
            "Recommended Size": list(sizes.values())
        }
        st.table(size_df)
        
        if not result['pose_detected']:
            st.warning("⚠️ Pose detection failed. Fallback measurements used. For better accuracy, ensure your full body is visible.")
    else:
        st.info("Upload and analyze an image to see results here.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #8b949e; font-size: 0.8rem;'>"
    "© 2026 VisionFit AI • Advanced Body Measurement System"
    "</div>",
    unsafe_allow_html=True
)
