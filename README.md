# Brain Tumor Detector Project

## Overview
A U-Net that outlines brain tumors in real MRI scans, pixel by pixel. This project follows the guide in the image:

- **Dataset**: Cheng dataset (3,064 MRI slices from 233 patients, each tumor outlined by hand)
- **Steps**:
  1. Download the brain tumor dataset (MRI slices with the tumor already outlined by hand).
  2. Resize the scans, normalize them, and split them by patient into train and test sets.
  3. Build a U-Net: an encoder that shrinks the image, a decoder that grows it back, and skip connections between them.
  4. Train it with Dice loss, because the tumor covers a tiny part of each scan.
  5. Draw your predicted outline on the scan next to the expert's outline.

## Setup

### Hardware
- **NVIDIA GPU (local)** – recommended for full training (CUDA, mixed precision).
- **CPU only** – slower; use smaller image size and fewer epochs.
- **Colab/Kaggle** – free cloud GPU; see `colab_setup.md` for instructions.

### Dataset
- **If you have the original figshare .mat files** – I'll provide a loader script (`load_cheng_mat.py`).
- **If you have Kaggle images + masks** – I'll provide a loader script (`load_kaggle.py`).
- **If you need to download** – see `download_dataset.md`.

### Requirements
- Python 3.9+
- PyTorch (with appropriate CUDA version if using GPU)
- torchvision
- numpy
- tqdm
- matplotlib
- opencv-python-headless

Install with:
```bash
pip install -r requirements.txt
```

## Project Structure
```
brain-tumor-detector/
├── data/
│   ├── raw/            # original dataset files
│   └── processed/      # resized, normalized, train/val split
├── src/
│   ├── __init__.py
│   ├── data.py         # dataset loading helpers
│   ├── model.py        # U-Net definition
│   ├── train.py        # training loop with Dice loss
│   ├── predict.py      # inference & visualization
│   └── utils.py        # misc utilities
├── notebooks/
│   └── 01_explore.ipynb  # optional exploratory notebook
├── requirements.txt
├── README.md
└── run.sh              # simple script to launch training
```

## Next Steps
1. **Download or verify dataset** – see `download_dataset.md`.
2. **Set up environment** – install dependencies.
3. **Run the data pipeline** – `python src/data.py`.
4. **Train the model** – `python src/train.py`.
5. **Visualize predictions** – `python src/predict.py`.

Happy coding! Let me know if you need help with any specific step.