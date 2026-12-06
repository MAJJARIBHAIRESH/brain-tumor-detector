# Google Colab Setup for Brain Tumor Detector

This guide helps you run the project in Google Colab (free GPU).

## Steps

1. **Create a new Colab notebook**
   - Go to https://colab.research.google.com/
   - Click "File" → "New notebook"

2. **Mount Google Drive** (optional but recommended)
   - Run this cell:
     ```python
     from google.colab import drive
     drive.mount('/content/drive')
     ```
   - This lets you store data and results between sessions

3. **Install dependencies**
   ```python
   !pip install -q torch torchvision
   !pip install -q nibabel opencv-python-headless matplotlib tqdm
   ```

4. **Upload your dataset**
   - If using Cheng .mat files:
     - Download from figshare (search "Cheng brain tumor dataset")
     - Upload the `data/raw/` folder to your Drive
   - If using Kaggle images/masks:
     - Download from Kaggle
     - Upload `data/raw/images/` and `data/raw/masks/` folders

5. **Set up the project**
   ```bash
   # Create project structure
   !mkdir -p brain-tumor-detector/src
   %cd brain-tumor-detector

   # Copy the source files (you can also clone a repo)
   %cp /content/your_copied_files/*.py src/
   %cp /content/your_copied_files/requirements.txt .
   %cp /content/your_copied_files/run.sh .
   ```

6. **Run a quick test**
   ```python
   !python -c "
   from src.data import load_cheng_dataset
   images, masks, patient_ids = load_cheng_dataset('./data/raw/', limit=5)
   print(f'Loaded {len(images)} samples')
   print(f'Image shape: {images.shape}')
   print(f'Mask shape: {masks.shape}')
   "
   ```

7. **Train the model**
   ```python
   !python src/train.py \
     --data_path ./data/raw/ \
     --dataset_type cheng \
     --epochs 10 \
     --batch_size 8 \
     --lr 1e-4 \
     --device cuda
   ```

8. **Visualize predictions**
   ```python
   from src.predict import visualize_side_by_side
   # After training, load your model and test image
   ```