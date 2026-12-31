"""
Multi-Disease Chest X-ray Diagnosis — Streamlit Web Application
=================================================================
An interactive diagnostic assistant that classifies chest X-ray images as
NORMAL or COVID-19 using a ResNet50 transfer-learning model, and explains
every prediction with a Grad-CAM heatmap.

Run with:
    streamlit run app.py

Requires `best_model.pth` (the checkpoint produced by the training notebook)
to be present in the same directory as this file.
"""

import io
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# --------------------------------------------------------------------------- #
# App configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Chest X-ray COVID-19 Diagnosis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "best_model.pth"
IMG_SIZE = 224
CLASS_NAMES = ["NORMAL", "COVID"]
DECISION_THRESHOLD = 0.40
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_METRICS = {
    "Accuracy": "83.5%",
    "Recall (COVID)": "86.6%",
    "Precision (COVID)": "63.7%",
    "F1-score (COVID)": "73.4%",
    "ROC-AUC": "92.6%",
}

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    .main { background-color: #f7f9fb; }
    .block-container { padding-top: 2rem; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        text-align: center;
    }
    .result-banner {
        padding: 1.1rem 1.5rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .banner-covid { background-color: #fdecea; color: #b3261e; border: 1px solid #f5c2bf; }
    .banner-normal { background-color: #e8f5e9; color: #1b6e2c; border: 1px solid #bfe6c4; }
    .disclaimer-box {
        background-color: #fff8e1;
        border: 1px solid #ffe08a;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.88rem;
        color: #6b5900;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Model loading (cached so it only happens once per session)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, device


inference_transforms = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
def register_gradcam_hooks(model):
    activations = {}
    gradients = {}

    def save_activation(module, inp, out):
        activations["value"] = out

    def save_gradient(module, grad_in, grad_out):
        gradients["value"] = grad_out[0]

    target_layer = model.layer4[-1]
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)

    return activations, gradients


def generate_gradcam(model, image_tensor, activations, gradients, device):
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(device)

    output = model(image_tensor)
    model.zero_grad()
    output.backward()

    pooled_gradients = torch.mean(gradients["value"], dim=[0, 2, 3])
    activation = activations["value"].squeeze(0).clone()

    for i in range(len(pooled_gradients)):
        activation[i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activation, dim=0).cpu().detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)
    return heatmap


def overlay_heatmap(pil_image, heatmap, img_size=IMG_SIZE, alpha=0.45):
    img_resized = np.array(pil_image.resize((img_size, img_size))).astype(np.float32) / 255.0
    heatmap_resized = cv2.resize(heatmap, (img_size, img_size))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    overlay = heatmap_color * alpha + img_resized * (1 - alpha)
    overlay = np.clip(overlay, 0, 1)
    return img_resized, heatmap_resized, overlay


def estimate_severity(heatmap, coverage_threshold=0.5):
    coverage = float((heatmap >= coverage_threshold).mean())
    if coverage < 0.05:
        label = "Minimal / Not significant"
    elif coverage < 0.15:
        label = "Mild"
    elif coverage < 0.30:
        label = "Moderate"
    else:
        label = "Severe"
    return coverage, label


# --------------------------------------------------------------------------- #
# Full prediction pipeline
# --------------------------------------------------------------------------- #
def predict(pil_image, model, device, activations, gradients):
    total_start = time.perf_counter()

    image_tensor = inference_transforms(pil_image)

    infer_start = time.perf_counter()
    with torch.no_grad():
        logit = model(image_tensor.unsqueeze(0).to(device))
        covid_probability = torch.sigmoid(logit).item()
    infer_end = time.perf_counter()

    normal_probability = 1.0 - covid_probability
    predicted_index = int(covid_probability > DECISION_THRESHOLD)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = covid_probability if predicted_index == 1 else normal_probability

    heatmap = generate_gradcam(model, image_tensor, activations, gradients, device)

    if predicted_class == "COVID":
        coverage, severity_label = estimate_severity(heatmap)
    else:
        coverage, severity_label = None, "N/A (Normal prediction)"

    total_end = time.perf_counter()

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "prob_normal": normal_probability,
        "prob_covid": covid_probability,
        "severity_label": severity_label,
        "heatmap_coverage": coverage,
        "heatmap": heatmap,
        "inference_ms": (infer_end - infer_start) * 1000,
        "total_ms": (total_end - total_start) * 1000,
    }


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🫁 About this Tool")
    st.write(
        "This application uses a **ResNet50** deep-learning model, trained on the "
        "**COVID-19 Radiography Database**, to screen chest X-rays for signs of "
        "COVID-19 and highlight the regions the model focused on using **Grad-CAM**."
    )

    st.markdown("### 📊 Model Performance (Test Set)")
    for name, value in MODEL_METRICS.items():
        c1, c2 = st.columns([2, 1])
        c1.write(name)
        c2.write(f"**{value}**")

    st.markdown("### ⚙️ Model Details")
    st.write(
        "- Architecture: ResNet50 (ImageNet transfer learning)\n"
        "- Input size: 224 × 224\n"
        "- Decision threshold: 0.40\n"
        "- Explainability: Grad-CAM (`layer4[-1]`)"
    )

    st.markdown(
        '<div class="disclaimer-box">⚠️ <b>Not a medical device.</b> '
        "For educational and research purposes only. Always consult a "
        "qualified radiologist or physician for an actual diagnosis.</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# Main layout
# --------------------------------------------------------------------------- #
st.title("🫁 Chest X-ray COVID-19 Diagnosis Assistant")
st.write(
    "Upload a chest X-ray image below to get an instant screening prediction, "
    "confidence score, and an explainable Grad-CAM visualization."
)

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
)

try:
    model, device = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False
    st.error(
        f"⚠️ Could not find the model checkpoint at `{MODEL_PATH}`. "
        "Please place `best_model.pth` (produced by the training notebook) "
        "in the same folder as this app before running predictions."
    )

if uploaded_file is not None and model_loaded:
    pil_image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")

    activations, gradients = register_gradcam_hooks(model)

    with st.spinner("Analyzing X-ray..."):
        result = predict(pil_image, model, device, activations, gradients)

    img_resized, heatmap_resized, overlay = overlay_heatmap(pil_image, result["heatmap"])

    # ---- Result banner ----
    banner_class = "banner-covid" if result["predicted_class"] == "COVID" else "banner-normal"
    icon = "🔴" if result["predicted_class"] == "COVID" else "🟢"
    st.markdown(
        f'<div class="result-banner {banner_class}">{icon} Prediction: '
        f'{result["predicted_class"]} &nbsp;|&nbsp; Confidence: {result["confidence"]:.1%}</div>',
        unsafe_allow_html=True,
    )

    # ---- Images ----
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Original X-ray")
        st.image(img_resized, use_container_width=True, clamp=True)
    with col2:
        st.subheader("Grad-CAM Heatmap")
        st.image(heatmap_resized, use_container_width=True, clamp=True, channels="GRAY")
    with col3:
        st.subheader("Overlay")
        st.image(overlay, use_container_width=True, clamp=True)

    st.divider()

    # ---- Probabilities + details ----
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.subheader("Class Probabilities")
        st.write(f"**NORMAL**: {result['prob_normal']:.1%}")
        st.progress(result["prob_normal"])
        st.write(f"**COVID**: {result['prob_covid']:.1%}")
        st.progress(result["prob_covid"])

    with col_b:
        st.subheader("Prediction Details")
        st.write(f"- **Decision threshold:** {DECISION_THRESHOLD}")
        st.write(f"- **Severity estimate:** {result['severity_label']}")
        if result["heatmap_coverage"] is not None:
            st.write(f"- **Heatmap high-activation coverage:** {result['heatmap_coverage']:.1%}")
        st.write(f"- **Inference time (model only):** {result['inference_ms']:.1f} ms")
        st.write(f"- **Total pipeline time:** {result['total_ms']:.1f} ms")

    st.info(
        "The severity estimate is a **heuristic** based on Grad-CAM heatmap coverage, "
        "not a clinically validated score."
    )

    # ---- Downloadable report ----
    report = f"""Chest X-ray COVID-19 Screening Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Predicted class     : {result['predicted_class']}
Confidence           : {result['confidence']:.2%}
Probability (Normal) : {result['prob_normal']:.2%}
Probability (COVID)  : {result['prob_covid']:.2%}
Decision threshold   : {DECISION_THRESHOLD}
Severity estimate     : {result['severity_label']}
Inference time (ms)   : {result['inference_ms']:.1f}

DISCLAIMER: This report was generated by an automated screening tool for
educational/research purposes only. It is NOT a medical diagnosis.
Please consult a qualified radiologist or physician.
"""
    st.download_button(
        "📄 Download Report",
        data=report,
        file_name="xray_screening_report.txt",
        mime="text/plain",
    )

elif not model_loaded:
    st.warning("Upload will be enabled once the model checkpoint is available.")
else:
    st.info("👆 Upload a chest X-ray image to begin.")
