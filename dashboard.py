import streamlit as st
import requests
import nibabel as nib
import numpy as np
import os

# --- Page Config ---
st.set_page_config(
    page_title="KidneyAI - Medical Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem;
    }
    h1 {
        color: #1e3a8a;
    }
    h2, h3 {
        color: #1e40af;
    }
    .stAlert {
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Constants & State ---
API_URL = "http://localhost:8000/predict"

if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None

# --- Helper Functions ---
def normalize_img(img):
    """Normalize image to 0-1 range for visualization"""
    min_val, max_val = np.min(img), np.max(img)
    if max_val == min_val:
        return np.zeros_like(img)
    return (img - min_val) / (max_val - min_val)

def create_overlay(img_slice, mask_slice, alpha=0.4):
    """Create an RGB overlay of the mask on the image"""
    img_norm = normalize_img(img_slice)
    
    # Create base RGB image (grayscale)
    rgb_img = np.stack([img_norm]*3, axis=-1)
    
    # Create overlay container
    overlay = np.zeros_like(rgb_img)
    
    # Mask colors: 1=Kidney (Green), 2=Tumor (Red)
    # Green channel for Kidney
    overlay[mask_slice == 1, 1] = 1.0 
    
    # Red channel for Tumor
    overlay[mask_slice == 2, 0] = 1.0
    
    # Identify where mask exists
    mask_indices = mask_slice > 0
    
    # Blend: original * (1-alpha) + overlay * alpha
    rgb_result = rgb_img.copy()
    rgb_result[mask_indices] = (
        rgb_img[mask_indices] * (1 - alpha) + 
        overlay[mask_indices] * alpha
    )
    
    return rgb_result

# --- Sidebar ---
with st.sidebar:
    st.title("🏥 KidneyAI")
    st.caption("v1.0.0 | Powered by MONAI")
    st.markdown("---")
    
    st.header("⚙️ Visualization")
    viz_alpha = st.slider("Segmentation Opacity", 0.0, 1.0, 0.4, 0.05)
    
    st.markdown("---")
    st.write("### ℹ️ Legend")
    st.markdown("""
    - 🟢 **Kidney** (Class 1)
    - 🔴 **Tumor** (Class 2)
    """)
    
    st.markdown("---")
    st.multiselect("Active Views", ["Axial", "Coronal", "Sagittal"], ["Axial"])

    st.markdown("---")
    st.markdown("### 👨‍💻 Developed By")
    st.markdown("**Abdullahi Ahmad**")
    st.markdown("[🌐 Portfolio](https://abdull6771.github.io/aahmad.github.io/)")


# --- Main Content ---
st.title("🩻 CT Scan Analysis Dashboard")
st.markdown("Automatic segmentation and volumetric analysis of kidney tumors using Deep Learning.")

# Upload Section
with st.expander("📂 File Upload", expanded=True):
    uploaded_file = st.file_uploader("Select NIfTI Scan (.nii.gz)", type=["nii", "gz"])
    
    if uploaded_file and st.button("🚀 Run Analysis", type="primary"):
        with st.spinner("Processing 3D Volume... this may take a moment."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                response = requests.post(API_URL, files=files)
                response.raise_for_status()
                st.session_state.analysis_data = response.json()
                st.success("Analysis Complete!")
            except Exception as e:
                st.error(f"Analysis Failed: {str(e)}")
                st.session_state.analysis_data = None

# Results Section
if st.session_state.analysis_data:
    data = st.session_state.analysis_data
    report = data.get('report', {})
    
    # Quick Check for Errors
    if data.get('status') == 'error':
        st.error(data.get('message'))
        st.stop()

    st.markdown("---")
    st.subheader("📊 Clinical Report")
    
    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Kidney Detected", "Yes" if report.get('kidney_detected') else "No")
    with c2:
        is_tumor = report.get('tumor_detected')
        st.metric("Tumor Detected", "Yes" if is_tumor else "No", 
                 delta="Critical" if is_tumor else "Clean", delta_color="inverse")
    with c3:
        st.metric("Tumor Volume", f"{report.get('tumor_volume_cc', 0)} cc")
    with c4:
        st.metric("Confidence Score", "94.2%") # Mock score for UI demo

    # Visualization
    st.markdown("---")
    st.subheader("🖼️ Interactive 3D Visualization")
    
    result_path = data.get('result_path')
    resampled_path = data.get('resampled_path')
    
    if result_path and os.path.exists(result_path) and resampled_path and os.path.exists(resampled_path):
        img_vol = nib.load(resampled_path).get_fdata()
        mask_vol = nib.load(result_path).get_fdata()

        tab1, tab2, tab3 = st.tabs(["Axial (Top-Down)", "Coronal (Front-Back)", "Sagittal (Side-View)"])
        
        # 1. Axial View
        with tab1:
            col_viz, col_ctrl = st.columns([3, 1])
            max_z = img_vol.shape[2] - 1
            with col_ctrl:
                slice_z = st.slider("Axial Slice", 0, max_z, max_z // 2, key="z")
            with col_viz:
                viz_img = np.rot90(img_vol[:, :, slice_z])
                viz_mask = np.rot90(mask_vol[:, :, slice_z])
                overlay = create_overlay(viz_img, viz_mask, viz_alpha)
                st.image(overlay, caption=f"Axial Slice {slice_z}", use_column_width=True, clamp=True)

        # 2. Coronal View
        with tab2:
            col_viz, col_ctrl = st.columns([3, 1])
            max_y = img_vol.shape[1] - 1
            with col_ctrl:
                slice_y = st.slider("Coronal Slice", 0, max_y, max_y // 2, key="y")
            with col_viz:
                viz_img = np.rot90(img_vol[:, slice_y, :])
                viz_mask = np.rot90(mask_vol[:, slice_y, :])
                overlay = create_overlay(viz_img, viz_mask, viz_alpha)
                st.image(overlay, caption=f"Coronal Slice {slice_y}", use_column_width=True, clamp=True)

        # 3. Sagittal View
        with tab3:
            col_viz, col_ctrl = st.columns([3, 1])
            max_x = img_vol.shape[0] - 1
            with col_ctrl:
                slice_x = st.slider("Sagittal Slice", 0, max_x, max_x // 2, key="x")
            with col_viz:
                viz_img = np.rot90(img_vol[slice_x, :, :])
                viz_mask = np.rot90(mask_vol[slice_x, :, :])
                overlay = create_overlay(viz_img, viz_mask, viz_alpha)
                st.image(overlay, caption=f"Sagittal Slice {slice_x}", use_column_width=True, clamp=True)

    else:
        st.warning("Result files not found on server. Please re-run analysis.")

# Footer
st.markdown("---")
st.markdown("<center><small>KidneyAI Medical Imaging System • 2026</small></center>", unsafe_allow_html=True)