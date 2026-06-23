import streamlit as st
import cv2
import numpy as np
import time

from PIL import Image
from tensorflow.keras.models import load_model
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI Image Denoising System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main{
    background-color:#f5f7fb;
}

.block-container{
    padding-top:2rem;
}

h1{
    color:#0f172a;
    text-align:center;
}

.metric-box{
    background:white;
    padding:18px;
    border-radius:15px;
    text-align:center;
    box-shadow:0px 0px 15px rgba(0,0,0,0.08);
}

.footer{
    text-align:center;
    color:gray;
    padding-top:20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_dncnn():
    return load_model("dncnn_model.keras")

model = load_dncnn()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🧠 AI Image Denoising")

st.sidebar.write("---")

st.sidebar.markdown("""
### Model

✅ DnCNN

### Framework

TensorFlow + Streamlit

### Developer

Shambhav Kumar

### Features

- Gaussian Noise Removal
- Deep CNN
- PSNR
- SSIM
- Download Output

""")

st.sidebar.write("---")

sigma = st.sidebar.slider(

    "Noise Level (σ)",

    5,

    50,

    25

)

# ==========================================================
# HEADER
# ==========================================================

st.title("🧠 AI Image Denoising System")

st.write(
"""
Upload an image.

The model will create a noisy version,
remove Gaussian Noise,
and reconstruct a clean image.
"""
)

uploaded_file = st.file_uploader(

    "Choose Image",

    type=["jpg","jpeg","png"]

)

# ==========================================================
# IMAGE PROCESSING
# ==========================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    original = np.array(image)

    original_h, original_w = original.shape[:2]

    resized = cv2.resize(
        original,
        (128, 128)
    )

    resized = resized.astype(np.float32) / 255.0

    # ------------------------------------------
    # Add Gaussian Noise
    # ------------------------------------------

    noise = np.random.normal(
        0,
        sigma / 255.0,
        resized.shape
    ).astype(np.float32)

    noisy = np.clip(
        resized + noise,
        0,
        1
    )

    # ------------------------------------------
    # Model Prediction
    # ------------------------------------------

    with st.spinner("Denoising Image..."):

        start = time.time()

        prediction = model.predict(
            np.expand_dims(noisy, axis=0),
            verbose=0
        )

        inference_time = time.time() - start

    denoised = np.clip(
        prediction[0],
        0,
        1
    )

    # ------------------------------------------
    # Convert to uint8
    # ------------------------------------------

    noisy_display = (noisy * 255).astype(np.uint8)

    denoised_display = (denoised * 255).astype(np.uint8)

    # ------------------------------------------
    # Resize back to original resolution
    # ------------------------------------------

    noisy_display = cv2.resize(
        noisy_display,
        (original_w, original_h),
        interpolation=cv2.INTER_CUBIC
    )

    denoised_display = cv2.resize(
        denoised_display,
        (original_w, original_h),
        interpolation=cv2.INTER_CUBIC
    )

    # ------------------------------------------
    # Calculate Metrics
    # ------------------------------------------

    psnr = peak_signal_noise_ratio(
        original.astype(np.float32) / 255.0,
        denoised_display.astype(np.float32) / 255.0,
        data_range=1
    )

    ssim = structural_similarity(
        original.astype(np.float32) / 255.0,
        denoised_display.astype(np.float32) / 255.0,
        channel_axis=2,
        data_range=1
    )

    # ------------------------------------------
    # Metrics
    # ------------------------------------------

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "PSNR",
            f"{psnr:.2f} dB"
        )

    with m2:
        st.metric(
            "SSIM",
            f"{ssim:.4f}"
        )

    with m3:
        st.metric(
            "Inference Time",
            f"{inference_time:.2f} sec"
        )

    st.write("---")

    # ------------------------------------------
    # Display Images
    # ------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("📷 Original")

        st.image(
            original,
            use_container_width=True
        )

    with col2:

        st.subheader(f"🔊 Noisy (σ={sigma})")

        st.image(
            noisy_display,
            use_container_width=True
        )

    with col3:

        st.subheader("✨ Denoised")

        st.image(
            denoised_display,
            use_container_width=True
        )

    # ==========================================================
    # DOWNLOAD BUTTON
    # ==========================================================

    st.write("")

    success, buffer = cv2.imencode(
        ".png",
        cv2.cvtColor(
            denoised_display,
            cv2.COLOR_RGB2BGR
        )
    )

    if success:

        st.download_button(

            label="📥 Download Denoised Image",

            data=buffer.tobytes(),

            file_name="denoised_image.png",

            mime="image/png",

            use_container_width=True

        )

    # ==========================================================
    # IMAGE INFORMATION
    # ==========================================================

    st.write("")

    st.subheader("📊 Image Information")

    info1, info2, info3 = st.columns(3)

    with info1:

        st.info(
            f"""
**Resolution**

{original_w} × {original_h}
"""
        )

    with info2:

        st.info(
            f"""
**Noise Level**

σ = {sigma}
"""
        )

    with info3:

        st.info(
            f"""
**Model**

DnCNN
"""
        )

# ==========================================================
# ABOUT
# ==========================================================

st.write("---")

st.subheader("📖 About this Project")

st.markdown("""

This application uses a **Deep Convolutional Neural Network (DnCNN)** trained to remove **Gaussian Noise** from images.

### 🔹 Technologies Used

- TensorFlow / Keras
- OpenCV
- NumPy
- Streamlit
- Scikit-Image

### 🔹 Features

- Upload JPG / PNG images
- Adjustable Gaussian Noise
- AI-based Image Denoising
- PSNR & SSIM Evaluation
- Processing Time
- Download Denoised Image

""")

# ==========================================================
# FOOTER
# ==========================================================

st.write("---")

st.markdown(
"""
<div style="text-align:center; color:gray; font-size:16px;">

🧠 <b>AI Image Denoising System</b><br><br>

Developed by <b>Shambhav Kumar</b><br>

TensorFlow • Streamlit • Deep Learning

</div>
""",
unsafe_allow_html=True
)        