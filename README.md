# 🧠 Brain Tumor Detector — Live MRI Segmentation with 2D U-Net

[![🚀 Live Demo](https://shields.io🚀_LIVE_DEMO-Open_MRI_Segmentation_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.app)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![Test Dice](https://shields.io)](#-quantitative-evaluation-patient-level-holdout)
[![Test IoU](https://shields.io)](#-quantitative-evaluation-patient-level-holdout)

👉 **[Click Here to Open the Live MRI Segmentation App](https://streamlit.app)**

## 🩺 Overview & Clinical Motivation

Manually outlining brain tumors across hundreds of MRI slices is slow and prone to inter-observer variation. **Brain Tumor Detector** trains a **2D U-Net** (`31.0M` trainable parameters) with **Soft Dice Loss** on the **Cheng Brain Tumor Dataset** (`3,064` T1-weighted contrast-enhanced MRI slices across `233` patients) to automatically segment tumor boundaries and calculate pixel overlap.

## 🎬 End-to-End Backend Pipeline (Animated Workflow)

![Brain Tumor Detector Backend Workflow](backend_workflow.gif)

## 🖼️ Unseen Patient Predictions (`Expert` vs. `U-Net`)

Evaluated on **521 held-out test slices from 46 unseen patients** (achieving up to **0.959 Dice** on individual scans):

![Original MRI vs Expert Ground Truth vs U-Net Prediction](test_predictions_grid.png)

- **Left:** Raw grayscale MRI input (`256×256`).
- **Center (Lime Green):** Radiologist ground-truth tumor contour.
- **Right (Red):** U-Net predicted tumor boundary & slice-level Dice overlap.

## 📊 Quantitative Evaluation (Patient-Level Holdout)

| Metric | Score | Details |
| :--- | :---: | :--- |
| 🎯 **Mean Test Dice Score** | **0.7334** | Measured across all **521** unseen test slices (46 patients) |
| 📐 **Mean Test IoU (Jaccard)** | **0.6412** | Strict intersection-over-union overlap metric |
| 🏆 **Peak Slice Dice** | **0.9590** | Near-exact boundary alignment on clear sagittal/axial views |
| 🔒 **Data Leakage Prevention** | **100%** | Strict patient-level split (`164` train / `23` val / `46` test patients) |

## 🏗️ Repository Structure

- `app.py` — Interactive Streamlit web app with live `.mat`/`.png` upload & confidence threshold slider
- `src/data.py` — HDF5 MATLAB v7.3 `.mat` loader & leakage-free patient-level dataset splitter
- `src/model.py` — 4-level 2D U-Net encoder-decoder with skip connections (`31M` parameters)
- `src/train.py` — Mixed-precision (`AMP`) training loop with Soft Dice Loss
- `src/predict.py` — CLI inference & contour overlay generator
- `unet_deploy.pth` — Compressed `float16` trained model checkpoint (`~59 MB`) for cloud deployment
- `samples/` — Unseen test patient MRI scans and ground-truth masks

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify data pipeline
python test_data.py

# 3. Train U-Net with Dice Loss (GPU recommended)
python -m src.train --data_path ./data/raw/ --dataset_type cheng --epochs 20 --batch_size 16 --device cuda

# 4. Launch the interactive Streamlit web app
streamlit run app.py
```

🔗 **Live App URL:** https://streamlit.app
