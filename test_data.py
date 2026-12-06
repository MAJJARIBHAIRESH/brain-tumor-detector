"""Simple test to verify data pipeline works"""

import torch
from src.data import load_cheng_dataset, patient_level_split, BrainTumorDataset, get_train_transform

# Test with a small subset
print("Testing data pipeline...")

try:
    # Load a small subset of data
    images, masks, patient_ids = load_cheng_dataset('./data/raw/', limit=5)
    print(f"Loaded {len(images)} samples")
    print(f"Image shape: {images.shape}")
    print(f"Mask shape: {masks.shape}")
    print(f"Patient IDs: {patient_ids}")

    # Split data
    train_ds, val_ds, test_ds = patient_level_split(images, masks, patient_ids, test_ratio=0.3, val_ratio=0.1)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples: {len(test_ds)}")

    # Test transforms
    transform = get_train_transform()
    sample_img, sample_mask = train_ds[0]
    print(f"Sample image shape: {sample_img.shape}")
    print(f"Sample mask shape: {sample_mask.shape}")

    print("✅ Data pipeline test PASSED")

except Exception as e:
    print(f"❌ Data pipeline test FAILED: {e}")
    import traceback
    traceback.print_exc()