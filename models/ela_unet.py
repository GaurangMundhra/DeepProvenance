"""
models/ela_unet.py
MODULE 2 — ELA-Fused U-Net for Manipulation Localization

Architecture:
  Input:   6-channel tensor (3 RGB + 3 ELA channels)
  Encoder: ResNet-34 (pretrained ImageNet)
  Decoder: U-Net with skip connections
  Output:  Binary mask (B, 1, H, W) — tampered regions = 1

Unique Technique: ELA (Error Level Analysis) reveals regions saved at different
JPEG compression levels. Feeding 6-channel (RGB + ELA) into U-Net enables
pixel-level localization that single-stream classifiers cannot achieve.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ─────────────────────────────────────────────────────────────────────────────
# 6-Channel ELA U-Net
# ─────────────────────────────────────────────────────────────────────────────
class ELAUNet(nn.Module):
    """
    6-channel U-Net with ResNet-34 encoder for pixel-level forgery localization.

    The standard ResNet-34 first conv expects 3 channels. We replace it with a
    6-channel conv that fuses RGB and ELA signals from the very first layer,
    allowing the encoder to learn joint pixel+compression-artifact representations.
    """

    def __init__(
        self,
        encoder_name: str = config.UNET_ENCODER,
        encoder_weights: str = "imagenet",
        in_channels: int = 6,         # RGB(3) + ELA(3)
        classes: int = 1,             # binary mask
    ):
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,   # raw logits; apply sigmoid externally
        )

        # Store metadata
        self.in_channels = in_channels
        self.classes = classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x — (B, 6, H, W) concatenation of [RGB, ELA]
        Returns:
            logits — (B, 1, H, W) raw logits (apply sigmoid for probabilities)
        """
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Returns binary mask (0 or 1)."""
        logits = self.forward(x)
        probs  = torch.sigmoid(logits)
        return (probs > threshold).float()


# ─────────────────────────────────────────────────────────────────────────────
# Combined BCE + Dice Loss
# ─────────────────────────────────────────────────────────────────────────────
class BCEDiceLoss(nn.Module):
    """Combines Binary Cross-Entropy and Dice loss for segmentation training."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight
        self.smooth      = smooth
        self.bce         = nn.BCEWithLogitsLoss()

    def dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat   = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        dice = 1.0 - (2.0 * intersection + self.smooth) / (
            probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        return dice.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss  = self.bce(logits, targets)
        dice_loss = self.dice_loss(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ─────────────────────────────────────────────────────────────────────────────
def inference_single(image_path: str, checkpoint_path: str = None, device: str = None) -> dict:
    """
    Run ELA U-Net on a single image to produce a manipulation mask.

    Args:
        image_path      — Path to input image
        checkpoint_path — Path to .pth checkpoint (None → random weights)
        device          — 'cuda' or 'cpu'

    Returns:
        dict with keys:
            mask_array      — (H, W) numpy binary mask
            tampered_ratio  — fraction of pixels flagged as tampered
            confidence      — mean sigmoid probability in tampered region
            overlay_b64     — base64-encoded red heatmap overlay PNG
    """
    from utils.ela import compute_ela
    from utils.heatmap_overlay import mask_to_overlay_b64

    if device is None:
        device = config.DEVICE

    model = ELAUNet()
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.to(device).eval()

    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((config.UNET_IMAGE_SIZE, config.UNET_IMAGE_SIZE))

    ela_img = compute_ela(image_path, quality=config.ELA_QUALITY, amplify=config.ELA_AMPLIFY)
    ela_resized = ela_img.resize((config.UNET_IMAGE_SIZE, config.UNET_IMAGE_SIZE))

    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    rgb_t = to_tensor(img_resized)    # (3, H, W)
    ela_t = to_tensor(ela_resized)    # (3, H, W)
    x = torch.cat([rgb_t, ela_t], dim=0).unsqueeze(0).to(device)  # (1, 6, H, W)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.sigmoid(logits).squeeze().cpu().numpy()

    mask    = (probs > 0.5).astype(np.uint8)
    tampered_ratio = float(mask.mean())
    confidence = float(probs[mask == 1].mean()) if mask.any() else 0.0

    overlay_b64 = mask_to_overlay_b64(img_resized, probs)

    return {
        "mask_array":     mask,
        "tampered_ratio": tampered_ratio,
        "confidence":     confidence,
        "overlay_b64":    overlay_b64,
    }


if __name__ == "__main__":
    model = ELAUNet()
    x = torch.randn(2, 6, 512, 512)
    out = model(x)
    print(f"[ELAUNet] output shape: {out.shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"[ELAUNet] Total parameters: {total:,}")
