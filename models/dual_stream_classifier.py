"""
models/dual_stream_classifier.py
MODULE 1 — Dual-Stream CNN + Frequency Forensics Classifier

Architecture:
  Stream A: EfficientNet-B4 fine-tuned on RGB pixel features
  Stream B: Custom CNN on FFT magnitude spectrum (frequency domain)
  Fusion:   Learned attention-weighted fusion → 3-class softmax

Unique Technique: AI generators leave periodic grid artifacts (GAN upsampling,
diffusion high-freq patterns) invisible to humans but detectable in FFT space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from PIL import Image
from torchvision import transforms

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Stream B: Frequency-Domain CNN
# ─────────────────────────────────────────────────────────────────────────────
class FrequencyCNN(nn.Module):
    """
    Operates on the log-magnitude FFT spectrum of an image.
    Designed to capture periodic artifacts left by upsampling in GAN/diffusion
    generators. Input: (B, 3, H, W) FFT magnitude maps.
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),  # 224→112

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),  # 112→56

            # Block 3 — captures mid-frequency periodic patterns
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),  # 56→28

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # → (B, 256, 4, 4)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# ─────────────────────────────────────────────────────────────────────────────
# Attention-Weighted Fusion Layer
# ─────────────────────────────────────────────────────────────────────────────
class AttentionFusion(nn.Module):
    """
    Learns a soft attention weight over [pixel_feat, freq_feat] to
    dynamically balance the two streams per sample.
    """

    def __init__(self, feat_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, pixel_feat: torch.Tensor, freq_feat: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([pixel_feat, freq_feat], dim=-1)
        weights = self.gate(combined)          # (B, 2)
        a_pixel = weights[:, 0:1]             # (B, 1)
        a_freq  = weights[:, 1:2]             # (B, 1)
        fused = a_pixel * pixel_feat + a_freq * freq_feat
        return fused


# ─────────────────────────────────────────────────────────────────────────────
# Full Dual-Stream Classifier
# ─────────────────────────────────────────────────────────────────────────────
class DualStreamClassifier(nn.Module):
    """
    Dual-Stream CNN + Frequency Forensics Classifier.

    Input:
        pixel_img  — (B, 3, 224, 224) normalized RGB image
        fft_img    — (B, 3, 224, 224) log-magnitude FFT spectrum per channel

    Output:
        logits     — (B, 3)  [REAL, AI_GENERATED, MANIPULATED]
        embeddings — (B, embed_dim) fused representation for interpretability
    """

    def __init__(
        self,
        num_classes: int = 3,
        embed_dim: int = config.CLASSIFIER_EMBED_DIM,
        efficientnet_name: str = config.CLASSIFIER_EFFICIENTNET,
        pretrained: bool = True,
    ):
        super().__init__()

        # ── Stream A: EfficientNet-B4 pixel backbone ──────────────────────
        self.pixel_backbone = timm.create_model(
            efficientnet_name,
            pretrained=pretrained,
            num_classes=0,            # remove head, get features
            global_pool="avg",
        )
        pixel_feat_dim = self.pixel_backbone.num_features  # 1792 for B4

        self.pixel_proj = nn.Sequential(
            nn.Linear(pixel_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # ── Stream B: Frequency CNN ────────────────────────────────────────
        self.freq_cnn = FrequencyCNN(embed_dim=embed_dim)

        # ── Attention Fusion ───────────────────────────────────────────────
        self.fusion = AttentionFusion(feat_dim=embed_dim)

        # ── Classifier Head ────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 2, num_classes),
        )

        self.num_classes = num_classes
        self.embed_dim = embed_dim

    def forward(
        self,
        pixel_img: torch.Tensor,
        fft_img: torch.Tensor,
    ) -> dict:
        # Stream A
        pixel_feat = self.pixel_backbone(pixel_img)   # (B, 1792)
        pixel_feat = self.pixel_proj(pixel_feat)       # (B, embed_dim)

        # Stream B
        freq_feat = self.freq_cnn(fft_img)             # (B, embed_dim)

        # Fuse
        fused = self.fusion(pixel_feat, freq_feat)     # (B, embed_dim)

        # Classify
        logits = self.classifier(fused)                # (B, num_classes)

        return {"logits": logits, "embeddings": fused}

    def predict_proba(self, pixel_img: torch.Tensor, fft_img: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities."""
        out = self.forward(pixel_img, fft_img)
        return F.softmax(out["logits"], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ─────────────────────────────────────────────────────────────────────────────
def inference_single(image_path: str, checkpoint_path: str = None, device: str = None) -> dict:
    """
    Run dual-stream classifier on a single image.

    Args:
        image_path      — Path to input image
        checkpoint_path — Path to .pth checkpoint (None → random weights)
        device          — 'cuda' or 'cpu'

    Returns:
        dict with keys:
            label       — predicted class name
            class_idx   — integer class index
            confidence  — float [0, 1]
            probabilities — {class_name: prob} dict
            embedding   — 256-dim feature vector (list)
    """
    from utils.fft_transform import compute_fft_features

    if device is None:
        device = config.DEVICE

    # Build model
    model = DualStreamClassifier(num_classes=config.CLASSIFIER_NUM_CLASSES)
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.to(device).eval()

    # Preprocess
    pixel_transform = transforms.Compose([
        transforms.Resize((config.CLASSIFIER_IMAGE_SIZE, config.CLASSIFIER_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    img = Image.open(image_path).convert("RGB")
    pixel_tensor = pixel_transform(img).unsqueeze(0).to(device)
    fft_tensor   = compute_fft_features(img, size=config.CLASSIFIER_FFT_SIZE).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(pixel_tensor, fft_tensor)
        probs = F.softmax(out["logits"], dim=-1).squeeze(0)

    class_idx  = int(probs.argmax().item())
    confidence = float(probs[class_idx].item())
    label      = config.CLASS_NAMES[class_idx]

    return {
        "label": label,
        "class_idx": class_idx,
        "confidence": confidence,
        "probabilities": {
            name: float(probs[i].item())
            for i, name in enumerate(config.CLASS_NAMES)
        },
        "embedding": out["embeddings"].squeeze(0).cpu().numpy().tolist(),
    }


if __name__ == "__main__":
    # Quick architecture sanity check
    model = DualStreamClassifier(num_classes=3)
    pixel = torch.randn(2, 3, 224, 224)
    fft   = torch.randn(2, 3, 224, 224)
    out   = model(pixel, fft)
    print(f"[DualStreamClassifier] logits shape: {out['logits'].shape}")
    print(f"[DualStreamClassifier] embedding shape: {out['embeddings'].shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"[DualStreamClassifier] Total parameters: {total:,}")
