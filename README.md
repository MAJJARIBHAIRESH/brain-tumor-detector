# 🧠 Brain Tumor Detector — Live MRI Segmentation with 2D U-Net

[![Live Demo](https://shields.io)](https://streamlit.app)
[![PyTorch](https://shields.io)](https://pytorch.org)

👉 **[Click Here to Open the Live MRI Segmentation App](https://streamlit.app)**

## 🩺 Overview & Clinical Motivation
**Brain Tumor Detector** utilizes a 2D U-Net (31.0M parameters) trained with Soft Dice Loss on the Cheng Brain Tumor Dataset (3,064 MRI slices across 233 patients) to automate tumor boundary segmentation and evaluate pixel overlap. 

## 📊 Quantitative Evaluation (Patient-Level Holdout)
- **Mean Test Dice Score:** 0.7334 (across 521 unseen test slices from 46 patients)
- **Mean Test IoU (Jaccard):** 0.6412
- **Peak Slice Dice:** 0.9590
- **Data Leakage Prevention:** 100% strict patient-level split

## 🚀 Quickstart
```bash
pip install -r requirements.txt
python -m src.train --data_path ./data/raw/ --dataset_type cheng --epochs 20 --batch_size 16 --device cuda
streamlit run app.py
```
🔗 **Live App URL:** https://streamlit.app
