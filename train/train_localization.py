"""
train/train_localization.py
MODULE 2 Training — ELA U-Net Manipulation Localization

Dataset: CASIA v2.0
  - Au/: authentic images (no mask needed)
  - Tp/: tampered images with ground-truth binary masks in mask/

Loss: Combined BCE + Dice loss (handles class imbalance in masks)
Strategy: Gradient accumulation for effective batch size 32 on 8GB GPU
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.ela_unet import ELAUNet, BCEDiceLoss
from utils.ela import compute_ela


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class CASIADataset(Dataset):
    """
    CASIA v2.0 dataset for manipulation localization.

    Expected directory structure:
        casia_v2/
            Au/           ← authentic images (label: all-zero mask)
            Tp/           ← tampered images
            mask/         ← binary mask PNGs corresponding to Tp images
    """

    def __init__(self, root_dir: str, split: str = "train", img_size: int = 512):
        self.root = Path(root_dir)
        self.img_size = img_size
        self.split = split
        self.samples = []  # (img_path, mask_path_or_None)
        self._load_samples()

        # Paired augmentation for image + mask (same spatial transforms)
        if split == "train":
            self.spatial_aug = A.Compose([
                A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.ElasticTransform(alpha=120, sigma=6, p=0.2),
            ], additional_targets={"mask": "mask"})
            self.pixel_aug = A.Compose([
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.4),
                A.GaussNoise(var_limit=(5, 25), p=0.3),
                A.ImageCompression(quality_lower=70, quality_upper=95, p=0.3),
            ])
        else:
            self.spatial_aug = A.Compose([
                A.Resize(img_size, img_size),
            ], additional_targets={"mask": "mask"})
            self.pixel_aug = None

        self.normalize = A.Compose([
            A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ToTensorV2(),
        ])

    def _load_samples(self):
        # Authentic images (zero masks)
        au_dir = self.root / "Au"
        if au_dir.exists():
            for p in au_dir.rglob("*"):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((str(p), None))  # None → all-zero mask

        # Tampered images with masks
        tp_dir   = self.root / "Tp"
        mask_dir = self.root / "mask"
        if tp_dir.exists():
            for p in tp_dir.rglob("*"):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    # Find corresponding mask
                    mask_path = mask_dir / (p.stem + ".png")
                    if not mask_path.exists():
                        mask_path = mask_dir / (p.stem + "_mask.png")
                    self.samples.append((str(p), str(mask_path) if mask_path.exists() else None))

        if not self.samples:
            print("[WARNING] No CASIA samples found. Using synthetic dummy data.")
            self.samples = [("__dummy__", "__dummy_mask__")] * 200

        # Train/val split
        import random
        random.seed(config.SEED)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * 0.85)
        if self.split == "train":
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        # Load image
        if img_path == "__dummy__":
            img_arr  = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            mask_arr = (np.random.rand(512, 512) > 0.8).astype(np.uint8)
            img = Image.fromarray(img_arr)
        else:
            img = Image.open(img_path).convert("RGB")
            img_arr = np.array(img)
            if mask_path and Path(mask_path).exists():
                m = Image.open(mask_path).convert("L")
                mask_arr = (np.array(m) > 127).astype(np.uint8)
            else:
                mask_arr = np.zeros((img_arr.shape[0], img_arr.shape[1]), dtype=np.uint8)

        # ELA map
        ela_img = compute_ela(img, quality=config.ELA_QUALITY, amplify=config.ELA_AMPLIFY)
        ela_arr = np.array(ela_img)

        # Spatial augmentation (same for image, ela, mask)
        aug = self.spatial_aug(image=img_arr, mask=mask_arr)
        img_aug  = aug["image"]
        mask_aug = aug["mask"]

        ela_aug_res = self.spatial_aug(image=ela_arr, mask=mask_arr)
        ela_aug = ela_aug_res["image"]

        # Pixel augmentation (image only)
        if self.pixel_aug:
            img_aug = self.pixel_aug(image=img_aug)["image"]

        # Normalize image and ela
        rgb_out = self.normalize(image=img_aug)["image"]    # (3, H, W)
        ela_norm = self.normalize(image=ela_aug)["image"]   # (3, H, W)

        # Concatenate to 6-channel tensor
        x = torch.cat([rgb_out, ela_norm], dim=0)           # (6, H, W)
        y = torch.from_numpy(mask_aug).float().unsqueeze(0) # (1, H, W)

        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch, accum_steps=4):
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"Epoch {epoch} [TRAIN]", leave=False)

    for step, (x, y) in enumerate(pbar):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with autocast(enabled=config.MIXED_PRECISION):
            logits = model(x)
            loss   = criterion(logits, y) / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss    += loss.item() * accum_steps * len(x)
        total_samples += len(x)
        pbar.set_postfix(loss=f"{total_loss/total_samples:.4f}")

    return total_loss / total_samples


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_iou, total_samples = 0.0, 0.0, 0

    for x, y in tqdm(loader, desc="[VAL]", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with autocast(enabled=config.MIXED_PRECISION):
            logits = model(x)
            loss   = criterion(logits, y)

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        # Compute IoU
        intersection = (preds * y).sum(dim=(2, 3))
        union        = (preds + y - preds * y).sum(dim=(2, 3))
        iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()

        total_loss    += loss.item() * len(x)
        total_iou     += iou * len(x)
        total_samples += len(x)

    return total_loss / total_samples, total_iou / total_samples


def main():
    torch.manual_seed(config.SEED)
    device = config.DEVICE
    print(f"[Localization Training] Device: {device}")

    train_ds = CASIADataset(str(config.CASIA_DIR), split="train", img_size=config.UNET_IMAGE_SIZE)
    val_ds   = CASIADataset(str(config.CASIA_DIR), split="val",   img_size=config.UNET_IMAGE_SIZE)
    print(f"[UNet] Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=config.UNET_BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.UNET_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
    )

    model     = ELAUNet().to(device)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=config.UNET_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)
    scaler    = GradScaler(enabled=config.MIXED_PRECISION)

    best_iou = 0.0
    history  = {"train_loss": [], "val_loss": [], "val_iou": []}

    for epoch in range(1, config.UNET_EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        scheduler.step(val_iou)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{config.UNET_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | {elapsed:.1f}s"
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_iou": val_iou,
                },
                config.UNET_CKPT,
            )
            print(f"  ✓ Best checkpoint saved (IoU={val_iou:.4f})")

    print(f"\n[Localization] Training complete. Best IoU: {best_iou:.4f}")
    with open(config.OUTPUTS_DIR / "localization_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
