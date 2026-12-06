# 🧠 Brain Tumor Detector — Live MRI Segmentation with 2D U-Net

[![Live Demo](https://shields.io)]([[https://streamlit.app](https://brain-tumor-detector-2hztylqtrmg5d5gk3ycd3z.streamlit.app/)]
[![PyTorch](https://shields.io)](https://pytorch.org)
[![Test Dice](https://shields.io)](#-quantitative-evaluation-patient-level-holdout)
[![Test IoU](https://shields.io)](#-quantitative-evaluation-patient-level-holdout)

👉 **[Click Here to Open the Live MRI Segmentation App](https://brain-tumor-detector-2hztylqtrmg5d5gk3ycd3z.streamlit.app/)**

## 🩺 Overview & Clinical Motivation
**Brain Tumor Detector** automates tumor boundary segmentation using a **2D U-Net** (31.0M parameters) trained with Soft Dice Loss on the **Cheng Brain Tumor Dataset** (3,064 MRI slices across 233 patients).

## 🎬 End-to-End Backend Pipeline & Predictions
![Brain Tumor Detector Backend Workflow](backend_workflow.gif)
![Original MRI vs Expert Ground Truth vs U-Net Prediction](test_predictions_grid.png)

## 📊 Quantitative Evaluation (Patient-Level Holdout)
- **Mean Test Dice Score:** 0.7334 (across 521 unseen test slices from 46 patients)
- **Mean Test IoU (Jaccard):** 0.6412
- **Peak Slice Dice:** 0.9590
- **Data Leakage Prevention:** 100% strict patient-level split

## 🚀 Quickstart
```bash
pip install -r requirements.txt
python test_data.py
python -m src.train --data_path ./data/raw/ --dataset_type cheng --epochs 20 --batch_size 16 --device cuda
streamlit run app.py
```

🔗 **Live App URL:** https://brain-tumor-detector-2hztylqtrmg5d5gk3ycd3z.streamlit.app/
