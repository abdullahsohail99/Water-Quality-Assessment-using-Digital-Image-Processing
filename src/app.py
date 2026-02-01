import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image
import cv2
import torch

from utils import apply_filters, IMG_SIZE
from train_cnn import WaterCNN

# ----------------- Paths & device -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

MODEL_PATH = os.path.join(MODEL_DIR, "water_cnn_pytorch.pt")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------- Load model & labels -----------------
with open(LABEL_MAP_PATH, "rb") as f:
    label_map = pickle.load(f)

model = WaterCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ----------------- Helper -----------------
def preprocess_pil_image(image: Image.Image):
    img = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    img_bgr = cv2.resize(img_bgr, IMG_SIZE)
    img_bgr = apply_filters(img_bgr)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = img_rgb.astype("float32") / 255.0
    img_rgb = np.transpose(img_rgb, (2, 0, 1))   # (C,H,W)
    img_rgb = np.expand_dims(img_rgb, axis=0)    # (1,C,H,W)

    tensor = torch.tensor(img_rgb, dtype=torch.float32).to(device)
    return tensor

# ----------------- Streamlit layout -----------------
st.set_page_config(
    page_title="Coastal Water Pollution Detection",
    page_icon="🌊",
    layout="wide"
)

# Custom CSS for nicer look
st.markdown(
    """
    <style>
    .big-title {
        font-size: 36px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        color: #cccccc;
        margin-bottom: 1.5rem;
    }
    .result-card {
        padding: 1.2rem 1.5rem;
        border-radius: 0.8rem;
        margin-top: 1rem;
    }
    .clean-card {
        background-color: #0f5132;
        color: white;
    }
    .polluted-card {
        background-color: #58151c;
        color: #f8d7da;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="big-title">🌊 Coastal Water Pollution Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Upload coastal water image, model will predict whether it is <b>Clean</b> or <b>Polluted</b>.</div>',
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1, 1.2])

with left_col:
    st.header("1️⃣ Upload image")
    uploaded_file = st.file_uploader("Choose a coastal water image", type=["jpg", "jpeg", "png"])

    threshold = st.slider(
        "Pollution threshold (higher = stricter detection)",
        min_value=0.3,
        max_value=0.7,
        value=0.5,
        step=0.01,
    )

    analyze_btn = st.button("Analyze", type="primary", use_container_width=True)

with right_col:
    st.header("2️⃣ Result")

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
    else:
        st.info("Please upload an image on the left to see the result here.")

    if uploaded_file is not None and analyze_btn:
        x = preprocess_pil_image(image)
        with torch.no_grad():
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)[0]
            polluted_prob = probs[1].item()

        is_polluted = polluted_prob >= threshold

        # Probability bar
        st.write("**Predicted probability (Polluted):**")
        st.progress(min(max(polluted_prob, 0.0), 1.0))

        # Result card
        if is_polluted:
            st.markdown(
                f'<div class="result-card polluted-card">'
                f'<h3>Result: POLLUTED WATER ❌</h3>'
                f'<p>Polluted probability: <b>{polluted_prob:.2f}</b><br>'
                f"Threshold used: <b>{threshold:.2f}</b></p>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-card clean-card">'
                f'<h3>Result: CLEAN WATER ✅</h3>'
                f'<p>Polluted probability: <b>{polluted_prob:.2f}</b><br>'
                f"Threshold used: <b>{threshold:.2f}</b></p>"
                f"</div>",
                unsafe_allow_html=True,
            )
