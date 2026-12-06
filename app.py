"""Streamlit web app for live Brain Tumor MRI Segmentation using trained 2D U-Net."""
import io
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import measure

from src.model import UNet

st.set_page_config(page_title="Brain Tumor Detector · 2D U-Net", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0284C7 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.2rem;
}
.hero h1 { margin: 0; font-size: 1.9rem; }
.hero p { margin: 0.35rem 0 0 0; opacity: 0.9; }
</style>
<div class="hero">
  <h1>🧠 Brain Tumor Detector — Live MRI Segmentation</h1>
  <p>2D U-Net (31.0M Params) · Trained on 3,064 Cheng MRI Slices · Patient-Level Holdout Test Dice: 0.7334</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = UNet(in_channels=1, out_channels=1).to(device)
    state = torch.load("unet_deploy.pth", map_location=device, weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    return model

def preprocess_bytes(raw_bytes: bytes, filename: str):
    if filename.lower().endswith(".mat"):
        with h5py.File(io.BytesIO(raw_bytes), "r") as f:
            root = f["cjdata"] if "cjdata" in f else f
            img = root["image"][()].T.astype(np.float32)
            msk = root["tumorMask"][()].T.astype(np.float32) if "tumorMask" in root else None
    else:
        img = np.array(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.float32)
        msk = None

    img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    img_256 = F.interpolate(img_t, size=(256, 256), mode="bilinear", align_corners=False).squeeze().numpy()
    mn, mx = img_256.min(), img_256.max()
    if mx > mn:
        img_256 = (img_256 - mn) / (mx - mn)

    msk_256 = None
    if msk is not None:
        msk_t = torch.from_numpy(msk).unsqueeze(0).unsqueeze(0)
        msk_256 = (F.interpolate(msk_t, size=(256, 256), mode="nearest").squeeze().numpy() > 0).astype(np.float32)
    return img_256, msk_256

model = load_model()

with st.sidebar:
    st.header("⚙️ Controls")
    threshold = st.slider("Segmentation Threshold", 0.10, 0.90, 0.50, 0.05)
    sample_files = sorted(Path("samples").glob("mri_*.png")) if Path("samples").exists() else []
    choice = st.selectbox("Choose Sample MRI Scan", [f.name for f in sample_files] if sample_files else ["Upload your own below"])
    uploaded = st.file_uploader("Or Upload MRI (.png, .jpg, .mat)", type=["png", "jpg", "jpeg", "mat"])

gt_mask = None
if uploaded is not None:
    mri_img, gt_mask = preprocess_bytes(uploaded.read(), uploaded.name)
    scan_label = uploaded.name
elif sample_files:
    sel_path = Path("samples") / choice
    mri_img, _ = preprocess_bytes(sel_path.read_bytes(), sel_path.name)
    mask_path = Path("samples") / choice.replace("mri_", "mask_")
    if mask_path.exists():
        gt_mask, _ = preprocess_bytes(mask_path.read_bytes(), mask_path.name)
        gt_mask = (gt_mask > 0.5).astype(np.float32)
    scan_label = choice
else:
    st.info("Upload an MRI slice (.png or .mat) in the sidebar to run segmentation.")
    st.stop()

with torch.no_grad():
    inp = torch.from_numpy(mri_img).unsqueeze(0).unsqueeze(0)
    prob_map = torch.sigmoid(model(inp)).squeeze().numpy()

pred_mask = (prob_map > threshold).astype(np.float32)
coverage = float(pred_mask.mean() * 100)

c1, c2, c3 = st.columns(3)
c1.metric("Scan", scan_label)
c2.metric("Predicted Tumor Area", f"{coverage:.2f}% of slice")
if gt_mask is not None:
    dice = (2.0 * (pred_mask * gt_mask).sum() + 1e-6) / (pred_mask.sum() + gt_mask.sum() + 1e-6)
    c3.metric("Dice Overlap vs. Doctor", f"{dice:.4f}")
else:
    c3.metric("Max Confidence", f"{prob_map.max()*100:.1f}%")

cols = st.columns(3 if gt_mask is not None else 2)
with cols[0]:
    st.subheader("1. Original MRI")
    st.image(mri_img, clamp=True, use_container_width=True)

idx_pred = 1
if gt_mask is not None:
    with cols[1]:
        st.subheader("2. Doctor Ground Truth (Green)")
        fig_gt, ax_gt = plt.subplots(figsize=(4, 4))
        ax_gt.imshow(mri_img, cmap="gray")
        for c in measure.find_contours(gt_mask, 0.5):
            ax_gt.plot(c[:, 1], c[:, 0], color="lime", linewidth=2)
        ax_gt.axis("off")
        st.pyplot(fig_gt, use_container_width=True)
    idx_pred = 2

with cols[idx_pred]:
    st.subheader(f"{idx_pred + 1}. U-Net Prediction (Red)")
    fig_pr, ax_pr = plt.subplots(figsize=(4, 4))
    ax_pr.imshow(mri_img, cmap="gray")
    for c in measure.find_contours(pred_mask, 0.5):
        ax_pr.plot(c[:, 1], c[:, 0], color="red", linewidth=2)
    ax_pr.axis("off")
    st.pyplot(fig_pr, use_container_width=True)
