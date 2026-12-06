"""Dataset loading and splitting for the Brain Tumor Detector project."""
import random
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def _read_mat_h5py(file_path):
    """Read MATLAB v7.3 (HDF5) Cheng .mat file (handles both cjdata group and top-level keys)."""
    with h5py.File(file_path, "r") as f:
        root = f["cjdata"] if "cjdata" in f else f

        def _get(keys):
            for k in keys:
                if k in root and isinstance(root[k], h5py.Dataset):
                    arr = root[k][()]
                    if arr.ndim == 2:
                        arr = arr.T
                    return arr
            return None

        return {
            "image": _get(("image", "images", "img", "scan")),
            "tumorMask": _get(("tumorMask", "tumorMasks", "mask", "masks")),
            "patientID": _get(("PID", "patientID", "patientIDs", "patientId", "id")),
        }


def load_cheng_mat(file_path):
    """Load a single Cheng .mat file (v7.3 HDF5 or legacy v7)."""
    image = mask = patient_id = None

    try:
        d = _read_mat_h5py(file_path)
        image, mask, patient_id = d["image"], d["tumorMask"], d["patientID"]
    except Exception:
        mat = scipy.io.loadmat(file_path)
        for k in ("image", "images", "img", "scan"):
            if k in mat:
                image = mat[k]
                break
        for k in ("tumorMask", "tumorMasks", "mask", "masks"):
            if k in mat:
                mask = mat[k]
                break
        for k in ("PID", "patientID", "patientIDs", "patientId", "id"):
            if k in mat:
                patient_id = mat[k]
                break

    if image is None or mask is None:
        raise ValueError(f"Could not read image/mask from {file_path}")

    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)

    if image.ndim == 2:
        image = image[np.newaxis, ...]
    elif image.ndim == 3 and image.shape[-1] in (1, 3):
        image = np.transpose(image, (2, 0, 1))

    if mask.ndim == 2:
        mask = mask[np.newaxis, ...]
    elif mask.ndim == 3 and mask.shape[-1] == 1:
        mask = np.transpose(mask, (2, 0, 1))

    # Resize to 256x256 immediately so all slices stack cleanly even if raw sizes differ
    if image.shape[-2:] != (256, 256):
        img_t = torch.from_numpy(image).unsqueeze(0)
        image = F.interpolate(img_t, size=(256, 256), mode="bilinear", align_corners=False).squeeze(0).numpy()
    if mask.shape[-2:] != (256, 256):
        msk_t = torch.from_numpy(mask).unsqueeze(0)
        mask = F.interpolate(msk_t, size=(256, 256), mode="nearest").squeeze(0).numpy()

    img_min, img_max = image.min(), image.max()
    if img_max > img_min:
        image = (image - img_min) / (img_max - img_min)

    mask = (mask > 0).astype(np.float32)

    if patient_id is None:
        patient_id = Path(file_path).stem
    else:
        arr = np.asarray(patient_id).ravel()
        if arr.size > 1 and np.issubdtype(arr.dtype, np.integer):
            patient_id = "".join(chr(int(c)) for c in arr if int(c) > 0)
        else:
            patient_id = str(arr[0].item() if hasattr(arr[0], "item") else arr[0])

    return image, mask, patient_id


def load_cheng_dataset(data_dir, limit=None):
    """Load all Cheng .mat files from a directory (recursively)."""
    data_dir = Path(data_dir)
    mat_files = sorted(data_dir.rglob("*.mat"))
    if limit:
        mat_files = mat_files[:limit]

    images, masks, patient_ids = [], [], []
    for f in mat_files:
        try:
            img, mask, pid = load_cheng_mat(str(f))
            images.append(img)
            masks.append(mask)
            patient_ids.append(pid)
        except Exception as e:
            print(f"Skipping {f}: {e}")

    if not images:
        raise RuntimeError(f"No valid .mat files found in {data_dir}")

    images = np.stack(images, axis=0)
    masks = np.stack(masks, axis=0)
    print(f"Loaded {len(images)} samples from {len(mat_files)} files")
    print(f"Image shape: {images.shape}, Mask shape: {masks.shape}")
    return images, masks, patient_ids


def load_kaggle_dataset(image_dir, mask_dir, limit=None):
    """Load Kaggle-style images + masks."""
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    patient_dirs = sorted([d for d in image_dir.iterdir() if d.is_dir()])
    images, masks, patient_ids = [], [], []
    count = 0

    for pdir in patient_dirs:
        img_files = sorted(pdir.glob("*.png")) + sorted(pdir.glob("*.jpg"))
        for img_path in img_files:
            if limit and count >= limit:
                break
            mask_path = mask_dir / pdir.name / img_path.name
            if not mask_path.exists():
                continue
            img = np.array(Image.open(img_path).convert("L").resize((256, 256)), dtype=np.float32) / 255.0
            mask = (np.array(Image.open(mask_path).convert("L").resize((256, 256)), dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
            images.append(img[np.newaxis, ...])
            masks.append(mask[np.newaxis, ...])
            patient_ids.append(pdir.name)
            count += 1

    images = np.stack(images, axis=0)
    masks = np.stack(masks, axis=0)
    return images, masks, patient_ids


class BrainTumorDataset(Dataset):
    """PyTorch Dataset for brain tumor segmentation."""

    def __init__(self, images, masks, transform=None):
        assert images.shape[0] == masks.shape[0]
        self.images = torch.from_numpy(images).float()
        self.masks = torch.from_numpy(masks).float()
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image, mask = self.images[idx], self.masks[idx]
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return image, mask


def patient_level_split(images, masks, patient_ids, test_ratio=0.2, val_ratio=0.1, seed=42):
    """Split dataset by patient to avoid data leakage."""
    patient_to_indices = {}
    for i, pid in enumerate(patient_ids):
        patient_to_indices.setdefault(pid, []).append(i)

    random.seed(seed)
    patient_ids_unique = list(patient_to_indices.keys())
    random.shuffle(patient_ids_unique)

    n_patients = len(patient_ids_unique)
    n_test = max(1, int(n_patients * test_ratio))
    n_val = max(1, int(n_patients * val_ratio))

    test_patients = set(patient_ids_unique[:n_test])
    val_patients = set(patient_ids_unique[n_test:n_test + n_val])

    train_idx, val_idx, test_idx = [], [], []
    for i, pid in enumerate(patient_ids):
        if pid in test_patients:
            test_idx.append(i)
        elif pid in val_patients:
            val_idx.append(i)
        else:
            train_idx.append(i)

    print(f"Patients: train={len(patient_ids_unique) - len(test_patients) - len(val_patients)}, val={len(val_patients)}, test={len(test_patients)}")
    print(f"Samples: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    return (
        BrainTumorDataset(images[train_idx], masks[train_idx], transform=get_train_transform(256)),
        BrainTumorDataset(images[val_idx], masks[val_idx], transform=get_val_transform(256)),
        BrainTumorDataset(images[test_idx], masks[test_idx], transform=get_val_transform(256)),
    )


def get_train_transform(img_size=256):
    """Training transform: flips and 90-degree rotations."""
    def transform(image, mask):
        if random.random() > 0.5:
            image = torch.flip(image, dims=[-1])
            mask = torch.flip(mask, dims=[-1])
        if random.random() > 0.5:
            image = torch.flip(image, dims=[-2])
            mask = torch.flip(mask, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            image = torch.rot90(image, k, dims=(-2, -1))
            mask = torch.rot90(mask, k, dims=(-2, -1))
        return image, mask
    return transform


def get_val_transform(img_size=256):
    """Validation transform."""
    def transform(image, mask):
        return image, mask
    return transform


def get_data_loaders(train_ds, val_ds, test_ds, batch_size=16, num_workers=0):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
