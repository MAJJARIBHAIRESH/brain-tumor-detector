# Downloading the Cheng Brain Tumor Dataset

## Original Source (figshare)
The Cheng et al. dataset is hosted on figshare (CC BY 4.0):
- **3,064 MRI slices** from **233 patients**
- Each tumor outlined by hand (expert ground truth)
- Format: `.mat` files (`1.mat` through `3064.mat`)

### Direct download
The original figshare link is available via the project links section. Once downloaded, place all `.mat` files in:
```
brain-tumor-detector/data/raw/
```

## Kaggle Alternative
If you prefer the Kaggle version (already split into images + masks):

1. Go to Kaggle: search "brain tumor dataset cheng"
2. Download the dataset (images + masks)
3. Organize as:
```
brain-tumor-detector/data/raw/
  images/
    patient_001/
      img1.png, img2.png, ...
    patient_002/
      ...
  masks/
    patient_001/
      mask1.png, mask2.png, ...
    ...
```

## Quick test (5-10 samples)
If you want to test the pipeline before downloading everything:

```bash
# Download just a few .mat files for testing
python -c "
from src.data import load_cheng_dataset
images, masks, patient_ids = load_cheng_dataset('./data/raw/', limit=10)
print(images.shape, masks.shape)
"
```

## Verify your download
After downloading, run this to confirm everything loads:

```bash
python -c "
from src.data import load_cheng_dataset
images, masks, patient_ids = load_cheng_dataset('./data/raw/')
print(f'Samples: {len(images)}')
print(f'Image shape: {images.shape}')
print(f'Mask shape: {masks.shape}')
print(f'Unique patients: {len(set(patient_ids))}')
"
```