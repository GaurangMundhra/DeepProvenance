"""
train/train_contrastive.py
MODULE 3 Training — GAN Fingerprint Attribution via SimCLR Contrastive Learning

Strategy:
  - Phase 1: Unsupervised contrastive pre-training with NT-Xent loss
  - Phase 2: Supervised fine-tuning of linear head for attribution
  - Both phases use the same backbone

Datasets:
  - 140k Real and Fake Faces (Kaggle) — StyleGAN2 vs Real
  - DiffusionDB subset (HuggingFace) — Stable Diffusion images
"""

import sys
import time
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.fingerprint_encoder import FingerprintEncoder, NTXentLoss


# ─────────────────────────────────────────────────────────────────────────────
# Contrastive Augmentation (two views per image)
# ─────────────────────────────────────────────────────────────────────────────
class ContrastiveAug:
    """
    Produces two randomly augmented views of the same image.
    Strong augmentation is critical for contrastive learning —
    the model must learn invariant representations despite heavy transforms.
    """

    def __init__(self, size: int = 224):
        self.transform = A.Compose([
            A.RandomResizedCrop(height=size, width=size, scale=(0.2, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
            A.ToGray(p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ToTensorV2(),
        ])

    def __call__(self, img_arr: np.ndarray) -> tuple:
        v1 = self.transform(image=img_arr)["image"]
        v2 = self.transform(image=img_arr)["image"]
        return v1, v2


# ─────────────────────────────────────────────────────────────────────────────
# Contrastive Dataset
# ─────────────────────────────────────────────────────────────────────────────
class FingerprintDataset(Dataset):
    """
    Dataset for contrastive + supervised attribution training.

    Directory structure:
        root/
            StyleGAN2/
            StableDiffusion/
            DALL-E/
            REAL/
    """

    CLASS_MAP = {name: i for i, name in enumerate(config.GENERATOR_CLASSES)}

    def __init__(self, root_dir: str, split: str = "train", img_size: int = 224):
        self.root     = Path(root_dir)
        self.split    = split
        self.img_size = img_size
        self.samples  = []  # (path, label_idx)
        self.aug      = ContrastiveAug(size=img_size)
        self._load_samples()

        # Val transform (single view, no strong aug)
        self.val_transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ToTensorV2(),
        ])

    def _load_samples(self):
        for gen_name, label in self.CLASS_MAP.items():
            gen_dir = self.root / gen_name
            if not gen_dir.exists():
                continue
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            paths = [p for p in gen_dir.rglob("*") if p.suffix.lower() in exts]
            random.seed(config.SEED)
            random.shuffle(paths)
            split_idx = int(len(paths) * 0.85)
            selected = paths[:split_idx] if self.split == "train" else paths[split_idx:]
            self.samples.extend([(str(p), label) for p in selected])

        if not self.samples:
            print("[WARNING] No fingerprint samples found. Using synthetic dummy data.")
            self.samples = [("__dummy__", i % len(config.GENERATOR_CLASSES)) for i in range(400)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        if path == "__dummy__":
            arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        else:
            try:
                img = Image.open(path).convert("RGB")
                arr = np.array(img)
            except Exception:
                arr = np.zeros((224, 224, 3), dtype=np.uint8)

        if self.split == "train":
            v1, v2 = self.aug(arr)
            return v1, v2, label
        else:
            t = self.val_transform(image=arr)["image"]
            return t, t, label  # same view twice for eval


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Contrastive Pre-training
# ─────────────────────────────────────────────────────────────────────────────
def train_contrastive_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Contrastive]", leave=False)

    for v1, v2, _ in pbar:
        v1 = v1.to(device, non_blocking=True)
        v2 = v2.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=config.MIXED_PRECISION):
            z1 = model(v1)["projection"]
            z2 = model(v2)["projection"]
            loss = criterion(z1, z2)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(v1)
        n += len(v1)
        pbar.set_postfix(loss=f"{total_loss/n:.4f}")

    return total_loss / n


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: Supervised Linear Probing
# ─────────────────────────────────────────────────────────────────────────────
def train_supervised_epoch(model, loader, optimizer, ce_loss, scaler, device, epoch):
    """Fine-tune only the classifier head, backbone frozen."""
    model.encoder.eval()      # freeze backbone
    model.projector.eval()    # freeze projector
    model.classifier_head.train()

    total_loss, correct, n = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Supervised]", leave=False)

    for v, _, labels in pbar:
        v      = v.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=config.MIXED_PRECISION):
            out    = model(v)
            loss   = ce_loss(out["class_logits"], labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds    = out["class_logits"].argmax(dim=-1)
        correct  += (preds == labels).sum().item()
        total_loss += loss.item() * len(v)
        n += len(v)
        pbar.set_postfix(loss=f"{total_loss/n:.4f}", acc=f"{correct/n:.3f}")

    return total_loss / n, correct / n


@torch.no_grad()
def validate_supervised(model, loader, device):
    model.eval()
    correct, n = 0, 0
    for v, _, labels in loader:
        v = v.to(device)
        labels = labels.to(device)
        out = model(v)
        preds = out["class_logits"].argmax(dim=-1)
        correct += (preds == labels).sum().item()
        n += len(v)
    return correct / n if n > 0 else 0.0


def main():
    torch.manual_seed(config.SEED)
    device = config.DEVICE
    print(f"[Contrastive Training] Device: {device}")

    # Combined fingerprint dataset directory
    data_root = config.DATA_DIR / "fingerprints"

    train_ds = FingerprintDataset(str(data_root), split="train", img_size=config.ENCODER_IMAGE_SIZE)
    val_ds   = FingerprintDataset(str(data_root), split="val",   img_size=config.ENCODER_IMAGE_SIZE)
    print(f"[Contrastive] Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=config.ENCODER_BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.ENCODER_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
    )

    model     = FingerprintEncoder(embed_dim=config.ENCODER_EMBED_DIM).to(device)
    nt_xent   = NTXentLoss(temperature=config.ENCODER_TEMPERATURE)
    ce_loss   = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = GradScaler(enabled=config.MIXED_PRECISION)

    # ── Phase 1: Contrastive Pre-training ──────────────────────────────────
    print("\n[Phase 1] Contrastive Pre-training")
    optimizer = optim.AdamW(model.parameters(), lr=config.ENCODER_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.ENCODER_EPOCHS)

    contrastive_epochs = config.ENCODER_EPOCHS // 2
    for epoch in range(1, contrastive_epochs + 1):
        t0 = time.time()
        loss = train_contrastive_epoch(model, train_loader, optimizer, nt_xent, scaler, device, epoch)
        scheduler.step()
        print(f"  Phase1 Epoch {epoch:3d}/{contrastive_epochs} | NT-Xent Loss: {loss:.4f} | {time.time()-t0:.1f}s")

    # ── Phase 2: Supervised Fine-tuning ────────────────────────────────────
    print("\n[Phase 2] Supervised Linear Probe Fine-tuning")
    # Only train classifier head
    optimizer2 = optim.Adam(model.classifier_head.parameters(), lr=1e-3)
    best_acc = 0.0

    supervised_epochs = config.ENCODER_EPOCHS // 2
    for epoch in range(1, supervised_epochs + 1):
        t0 = time.time()
        loss, acc = train_supervised_epoch(model, train_loader, optimizer2, ce_loss, scaler, device, epoch)
        val_acc = validate_supervised(model, val_loader, device)
        print(f"  Phase2 Epoch {epoch:3d}/{supervised_epochs} | Loss: {loss:.4f} | "
              f"Train Acc: {acc:.3f} | Val Acc: {val_acc:.3f} | {time.time()-t0:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                },
                config.ENCODER_CKPT,
            )
            print(f"  ✓ Best checkpoint saved (val_acc={val_acc:.4f})")

    print(f"\n[Contrastive] Training complete. Best attribution accuracy: {best_acc:.4f}")

    # Build and save embedding bank for k-NN inference
    print("[Contrastive] Building embedding bank for k-NN inference...")
    model.eval()
    all_embeds, all_labels = [], []
    with torch.no_grad():
        for v, _, labels in val_loader:
            v = v.to(device)
            emb = model(v)["projection"].cpu().numpy()
            all_embeds.append(emb)
            all_labels.extend(labels.tolist())

    np.save(config.OUTPUTS_DIR / "embedding_bank.npy", np.vstack(all_embeds))
    np.save(config.OUTPUTS_DIR / "embedding_labels.npy", np.array(all_labels))
    print(f"[Contrastive] Embedding bank saved: {np.vstack(all_embeds).shape}")


if __name__ == "__main__":
    main()
