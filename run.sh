#!/bin/bash
# Quick start script for Brain Tumor Detector
# Run this from the project root directory

set -e

echo "=== Brain Tumor Detector ==="
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Download dataset (if not already present)
if [ ! -d "data/raw" ]; then
    echo ""
    echo "Please download the Cheng dataset first:"
    echo "  See download_dataset.md for instructions"
    echo "  Place files in data/raw/"
    echo ""
    exit 1
fi

echo ""
echo "Dataset found. Running quick test..."
python -c "
from src.data import load_cheng_dataset
images, masks, patient_ids = load_cheng_dataset('./data/raw/', limit=10)
print(f'Loaded {len(images)} samples')
print(f'Image shape: {images.shape}')
print(f'Mask shape: {masks.shape}')
print('Data pipeline OK!')
"

echo ""
echo "All done! You can now train with:"
echo "  python src/train.py --data_path ./data/raw/ --dataset_type cheng"