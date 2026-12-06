"""Training script for Brain Tumor Detector U-Net

Usage:
    python train.py --data_path ./data/processed/ \
                    --model_path ./checkpoints/unet.pth \
                    --epochs 100 \
                    --batch_size 16 \
                    --lr 1e-4 \
                    --device cuda

Follows the guide: train with Dice loss because the tumor covers
a tiny part of each scan.
"""

import argparse
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import numpy as np

from src.data import (
    BrainTumorDataset,
    load_cheng_dataset,
    load_kaggle_dataset,
    patient_level_split,
    get_train_transform,
    get_val_transform,
    get_data_loaders,
)
from src.model import UNet, count_parameters
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm


def dice_loss(pred, target, smooth=1e-6):
    """Dice loss for binary segmentation."""
    pred = torch.sigmoid(pred)
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)



def train_one_epoch(model, loader, optimizer, device, scaler, epoch, writer):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)

    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast():
            outputs = model(images)
            loss = dice_loss(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader)
    writer.add_scalar("train_loss", avg_loss, epoch)
    return avg_loss


@torch.no_grad()
def validate(model, loader, device, epoch, writer):
    model.eval()
    total_loss = 0
    dice_scores = []

    pbar = tqdm(loader, desc=f"Epoch {epoch} [val]", leave=False)

    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss = dice_loss(outputs, masks)
            pred_probs = torch.sigmoid(outputs)

            intersection = (pred_probs * masks).sum()
            pred_sum = pred_probs.sum()
            mask_sum = masks.sum()
            dice = (2. * intersection + 1e-6) / (pred_sum + mask_sum + 1e-6)
            dice_scores.append(dice.item())

        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader)
    avg_dice = np.mean(dice_scores)
    writer.add_scalar("val_loss", avg_loss, epoch)
    writer.add_scalar("val_dice", avg_dice, epoch)

    return avg_loss, avg_dice


def main():
    parser = argparse.ArgumentParser(description="Train Brain Tumor U-Net")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to dataset (.mat files for Cheng, or images/masks folders for Kaggle)")
    parser.add_argument("--dataset_type", type=str, default="cheng", choices=["cheng", "kaggle"],
                        help="Dataset type: cheng (.mat files) or kaggle (images+masks)")
    parser.add_argument("--mask_dir", type=str, default=None,
                        help="Path to masks folder (only needed for Kaggle format)")
    parser.add_argument("--model_path", type=str, default="checkpoints/unet.pth",
                        help="Checkpoint path")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--base_features", type=int, default=64,
                        help="Base feature size for U-Net")
    parser.add_argument("--log_dir", type=str, default="runs",
                        help="TensorBoard log directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Setup directories
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # TensorBoard
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, timestamp))

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading data...")
    if args.dataset_type == "cheng":
        images, masks, patient_ids = load_cheng_dataset(args.data_path)
    else:
        if not args.mask_dir:
            raise ValueError("--mask_dir is required for Kaggle dataset type")
        images, masks, patient_ids = load_kaggle_dataset(args.data_path, args.mask_dir)

    # Split by patient (avoids data leakage)
    train_ds, val_ds, test_ds = patient_level_split(
        images, masks, patient_ids,
        test_ratio=0.2, val_ratio=0.1, seed=args.seed
    )

    # Data loaders
    train_loader, val_loader, test_loader = get_data_loaders(
    train_ds, val_ds, test_ds, batch_size=args.batch_size, num_workers=0
)


    # Model
    print("Creating model...")
    model = UNet(in_channels=1, out_channels=1, base_features=args.base_features)
    print(f"Trainable parameters: {count_parameters(model):,}")
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    scaler = GradScaler()
    best_val_dice = 0.0

    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler, epoch, writer)
        val_loss, val_dice = validate(model, val_loader, device, epoch, writer)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")

        scheduler.step(val_loss)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_loss": val_loss,
            }, args.model_path)
            print("  ★ Saved new best model checkpoint")

        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

    writer.close()
    print("Training completed!")


if __name__ == "__main__":
    main()