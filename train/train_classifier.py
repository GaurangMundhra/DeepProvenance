"""
train/train_classifier.py
MODULE 1 Training — Dual-Stream CNN + Frequency Forensics Classifier

Datasets:
  - CIFAKE (Kaggle): 60k real + 60k AI-generated images
  - CASIA v2.0: manipulated/spliced images with authentic pairs

Training strategy:
  - Mixed precision (torch.cuda.amp) for RTX 4060 8GB
  - Cosine LR schedule with warmup
  - Heavy augmentation via albumentations
  - Saves best checkpoint by validation accuracy
"""

import os
import sys
import time
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.dual_stream_classifier import DualStreamClassifier
from utils.fft_transform import compute_fft_features


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class ForensicsDataset(Dataset):
    """
    Combined dataset for Module 1.
    Expects directory structure:
        root/
            REAL/       ← authentic images
            AI_GENERATED/  ← GAN / diffusion generated images
            MANIPULATED/   ← spliced / manipulated images
    """

    CLASS_MAP = {"REAL": 0, "AI_GENERATED": 1, "MANIPULATED": 2}

    def __init__(self, root_dir: str, split: str = "train", img_size: int = 224):
        self.root = Path(root_dir)
        self.split = split
        self.img_size = img_size
        self.samples = []  # (path, label_idx)
        self._load_samples()

        # Augmentation for training
        if split == "train":
            self.aug = A.Compose([
                A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.2),
                A.ImageCompression(quality_lower=60, quality_upper=95, p=0.4),
                A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
                ToTensorV2(),
            ])
        else:
            self.aug = A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
                ToTensorV2(),
            ])

    def _load_samples(self):
        for class_name, label in self.CLASS_MAP.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                print(f"[WARNING] Class dir not found: {class_dir}")
                continue
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            paths = [p for p in class_dir.rglob("*") if p.suffix.lower() in exts]
            # Train/val split (80/20)
            random.seed(config.SEED)
            random.shuffle(paths)
            split_idx = int(len(paths) * 0.8)
            if self.split == "train":
                selected = paths[:split_idx]
            else:
                selected = paths[split_idx:]
            self.samples.extend([(str(p), label) for p in selected])

        if not self.samples:
            print("[WARNING] No samples found. Using synthetic dummy data for testing.")
            self.samples = [("__dummy__", i % 3) for i in range(300)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        if path == "__dummy__":
            arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
        else:
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                arr = np.zeros((224, 224, 3), dtype=np.uint8)
                img = Image.fromarray(arr)

        # FFT features (computed before augmentation for frequency accuracy)
        fft_tensor = compute_fft_features(img, size=self.img_size)

        # Albumentations augmentation
        aug_result = self.aug(image=np.array(img))
        pixel_tensor = aug_result["image"]   # (3, H, W)

        return pixel_tensor, fft_tensor, label


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [TRAIN]", leave=False)

    for pixel, fft, labels in pbar:
        pixel  = pixel.to(device, non_blocking=True)
        fft    = fft.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=config.MIXED_PRECISION):
            out  = model(pixel, fft)
            loss = criterion(out["logits"], labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        preds = out["logits"].argmax(dim=-1)
        total_correct += (preds == labels).sum().item()
        total_loss    += loss.item() * len(labels)
        total_samples += len(labels)

        pbar.set_postfix(
            loss=f"{total_loss/total_samples:.4f}",
            acc=f"{total_correct/total_samples:.3f}"
        )

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for pixel, fft, labels in tqdm(loader, desc="[VAL]", leave=False):
        pixel  = pixel.to(device, non_blocking=True)
        fft    = fft.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=config.MIXED_PRECISION):
            out  = model(pixel, fft)
            loss = criterion(out["logits"], labels)

        preds = out["logits"].argmax(dim=-1)
        total_correct += (preds == labels).sum().item()
        total_loss    += loss.item() * len(labels)
        total_samples += len(labels)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = total_correct / total_samples
    return total_loss / total_samples, acc, all_preds, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = config.DEVICE
    print(f"[Classifier Training] Device: {device}")

    # Check for dataset; fall back to synthetic if not present
    data_root = config.DATA_DIR / "forensics_combined"
    if not data_root.exists():
        print(f"[WARNING] Dataset not found at {data_root}. Using synthetic data.")
        print("  Run: python data/prepare_classifier_data.py to organize datasets.")

    train_ds = ForensicsDataset(str(data_root), split="train", img_size=config.CLASSIFIER_IMAGE_SIZE)
    val_ds   = ForensicsDataset(str(data_root), split="val",   img_size=config.CLASSIFIER_IMAGE_SIZE)
    print(f"[Classifier] Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # Class-balanced sampler
    labels_list = [s[1] for s in train_ds.samples]
    class_counts = np.bincount(labels_list, minlength=3)
    weights = 1.0 / (class_counts[labels_list] + 1e-6)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=config.CLASSIFIER_BATCH_SIZE,
        sampler=sampler, num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.CLASSIFIER_BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    # Model
    model = DualStreamClassifier(
        num_classes=config.CLASSIFIER_NUM_CLASSES,
        embed_dim=config.CLASSIFIER_EMBED_DIM,
        pretrained=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Classifier] Params: {total_params:,} total, {trainable:,} trainable")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=config.CLASSIFIER_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.CLASSIFIER_EPOCHS, eta_min=1e-6
    )
    scaler = GradScaler(enabled=config.MIXED_PRECISION)

    # Training
    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, config.CLASSIFIER_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch
        )
        val_loss, val_acc, preds, gts = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{config.CLASSIFIER_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} | "
            f"LR: {lr:.2e} | {elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "config": {
                        "num_classes": config.CLASSIFIER_NUM_CLASSES,
                        "embed_dim": config.CLASSIFIER_EMBED_DIM,
                    },
                },
                config.CLASSIFIER_CKPT,
            )
            print(f"  ✓ Best checkpoint saved (val_acc={val_acc:.4f})")

    print(f"\n[Classifier] Training complete. Best val accuracy: {best_val_acc:.4f}")

    # Save training history
    with open(config.OUTPUTS_DIR / "classifier_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return best_val_acc


if __name__ == "__main__":
    main()
