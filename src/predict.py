"""Inference script for Brain Tumor Detector

Usage:
    python predict.py --model_path ./checkpoints/unet.pth \
                      --input_image ./data/sample/mri_slice.png \
                      --output_dir ./results/

Step 5 from the guide: Draw your predicted outline on the scan
next to the expert's outline.
"""

import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage import measure

from src.model import UNet


def load_model(model_path, device, base_features=64):
    model = UNet(in_channels=1, out_channels=1, base_features=base_features)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(image_path, img_size=256):
    img = Image.open(image_path).convert("L")
    img = img.resize((img_size, img_size), Image.BILINEAR)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    return img_tensor, img


def predict(model, image_tensor, device, threshold=0.5):
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.sigmoid(logits)
        pred_mask = (probs > threshold).float()
    return probs.cpu().numpy()[0, 0], pred_mask.cpu().numpy()[0, 0]


def overlay_outline(image, mask, color="red"):
    """Overlay outline (contour) of mask on image."""
    fig, ax = plt.subplots(1, 1)
    ax.imshow(image, cmap="gray")
    if mask.sum() > 0:
        contours = measure.find_contours(mask, level=0.5)
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], color=color, linewidth=2)
    ax.axis("off")
    return fig


def visualize_side_by_side(original, expert_mask, pred_mask, pred_prob, output_path=None):
    """Show original image with expert and predicted outlines side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Original image
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original MRI")
    axes[0].axis("off")

    # Expert outline
    axes[1].imshow(original, cmap="gray")
    if expert_mask is not None and expert_mask.sum() > 0:
        contours = measure.find_contours(expert_mask, level=0.5)
        for contour in contours:
            axes[1].plot(contour[:, 1], contour[:, 0], color="lime", linewidth=2)
    axes[1].set_title("Expert Outline")
    axes[1].axis("off")

    # Predicted outline
    axes[2].imshow(original, cmap="gray")
    if pred_mask.sum() > 0:
        contours = measure.find_contours(pred_mask, level=0.5)
        for contour in contours:
            axes[2].plot(contour[:, 1], contour[:, 0], color="red", linewidth=2)
    axes[2].set_title(f"Predicted Outline\n(Dice prob mean: {pred_prob.mean():.3f})")
    axes[2].axis("off")

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Predict brain tumor segmentation")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--input_image", type=str, required=True, help="Path to input MRI image")
    parser.add_argument("--expert_mask", type=str, default=None,
                        help="Path to expert mask (optional, for comparison)")
    parser.add_argument("--output_dir", type=str, default="./results/", help="Output directory")
    parser.add_argument("--img_size", type=int, default=256, help="Image size for model")
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model from {args.model_path}...")
    model = load_model(args.model_path, args.device)

    print(f"Processing {args.input_image}...")
    image_tensor, original_img = preprocess_image(args.input_image, args.img_size)

    prob_mask, pred_mask = predict(model, image_tensor, args.device, args.threshold)

    # Load expert mask if provided
    expert_mask = None
    if args.expert_mask and os.path.exists(args.expert_mask):
        expert_img = Image.open(args.expert_mask).convert("L")
        expert_img = expert_img.resize((args.img_size, args.img_size), Image.BILINEAR)
        expert_mask = (np.array(expert_img, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)

    # Output path
    base_name = os.path.splitext(os.path.basename(args.input_image))[0]
    output_path = os.path.join(args.output_dir, f"{base_name}_prediction.png")

    visualize_side_by_side(original_img, expert_mask, pred_mask, prob_mask, output_path)

    # Print stats
    print(f"Prediction stats:")
    print(f"  Probability range: [{prob_mask.min():.4f}, {prob_mask.max():.4f}]")
    print(f"  Predicted mask coverage: {pred_mask.sum() * 100 / pred_mask.size:.2f}% of pixels")


if __name__ == "__main__":
    main()