"""U-Net model for brain tumor segmentation.

The classic U-Net:
- Encoder that shrinks the image (downsampling path)
- Decoder that grows it back (upsampling path)
- Skip connections between matching encoder/decoder levels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv -> BatchNorm -> ReLU) x 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Encoder block: max pool then double convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Decoder block: upsample, concatenate skip, then double convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                     kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle odd spatial sizes by padding if necessary
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                      diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([skip, x], dim=1)  # skip connection
        return self.conv(x)


class OutConv(nn.Module):
    """Final 1x1 conv to single-channel logits."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Standard U-Net for binary segmentation.

    Args:
        in_channels: number of input channels (1 for grayscale MRI, 3 for RGB)
        out_channels: number of output classes (1 for binary tumor mask)
        base_features: width of first level (64 in original paper)
    """

    def __init__(self, in_channels=1, out_channels=1, base_features=64):
        super().__init__()
        f = base_features

        # Encoder
        self.inc = DoubleConv(in_channels, f)          # 256 -> 256
        self.down1 = Down(f, f * 2)                    # 128
        self.down2 = Down(f * 2, f * 4)                # 64
        self.down3 = Down(f * 4, f * 8)                # 32
        self.down4 = Down(f * 8, f * 16)               # 16 (bottleneck)

        # Decoder
        self.up1 = Up(f * 16, f * 8)
        self.up2 = Up(f * 8, f * 4)
        self.up3 = Up(f * 4, f * 2)
        self.up4 = Up(f * 2, f)

        # Output
        self.outc = OutConv(f, out_channels)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)  # raw logits (apply sigmoid for probabilities)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = UNet(in_channels=1, out_channels=1)
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Trainable parameters: {count_parameters(model):,}")