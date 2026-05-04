# =============================================================================
# DeepProvenance - Module 2: ELA U-Net Manipulation Localization
# Colab Training Script (run with: !python colab_train_module2.py)
# GPU: Google Colab T4  |  Framework: PyTorch + Mixed Precision
# =============================================================================

# =============================================================================
# SECTION 1: IMPORTS AND PATH VARIABLES
# =============================================================================

import sys
import os
import subprocess
import time
import shutil
import zipfile
import json
import random
import io

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Auto-install missing packages
# ---------------------------------------------------------------------------
def pip_install(*packages):
    for pkg in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import segmentation_models_pytorch as smp
except ImportError:
    pip_install("segmentation-models-pytorch")
    import segmentation_models_pytorch as smp

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    pip_install("albumentations")
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

try:
    from PIL import Image
except ImportError:
    pip_install("Pillow")
    from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Paths — mirrors Module 1 layout
# ---------------------------------------------------------------------------
DRIVE_PATH      = '/content/drive/MyDrive/DeepProvenance'
CHECKPOINT_DIR  = f'{DRIVE_PATH}/checkpoints'
DATA_DIR        = '/content/data'
PROJECT_DIR     = '/content/DeepProvenance'

CASIA_ZIP_NAME  = 'CASIA2.zip'
CASIA_ZIP_PATH  = f'{DRIVE_PATH}/{CASIA_ZIP_NAME}'
CASIA_DIR       = f'{DATA_DIR}/casia_v2'

LOCAL_CKPT_DIR  = f'{PROJECT_DIR}/checkpoints'
BEST_CKPT_LOCAL = f'{LOCAL_CKPT_DIR}/ela_unet_best.pth'
BEST_CKPT_DRIVE = f'{CHECKPOINT_DIR}/ela_unet_best.pth'
VIZ_LOCAL       = f'{LOCAL_CKPT_DIR}/module2_viz.png'
VIZ_DRIVE       = f'{CHECKPOINT_DIR}/module2_viz.png'

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_EPOCHS  = 25
BATCH_SIZE  = 8
LR          = 1e-4
PATIENCE    = 5
IMAGE_SIZE  = 256          # U-Net input size (must be divisible by 32)
ELA_QUALITY = 90           # JPEG quality for ELA compression
SEED        = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# =============================================================================
# SECTION 2: GPU CHECK
# =============================================================================

def check_gpu() -> torch.device:
    if not torch.cuda.is_available():
        print("=" * 60)
        print("  ERROR: No GPU detected.")
        print("  Runtime → Change runtime type → GPU (T4)")
        print("=" * 60)
        sys.exit(1)
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU    : {name}")
    print(f"  VRAM   : {mem:.1f} GB")
    print(f"  CUDA   : {torch.version.cuda}")
    print(f"  PyTorch: {torch.__version__}")
    return torch.device("cuda")


# =============================================================================
# SECTION 3: ELA (Error Level Analysis) PREPROCESSING
# =============================================================================
# ELA detects JPEG compression inconsistencies left by splicing/copy-move.
# Algorithm:
#   1. Re-save image at a fixed JPEG quality (e.g. Q=90)
#   2. Compute per-pixel absolute difference: |original - recompressed|
#   3. Scale by factor to amplify subtle differences
# The resulting 3-channel map is concatenated with the RGB image → 6 channels.
# =============================================================================

def compute_ela(image: Image.Image, quality: int = ELA_QUALITY, scale: float = 10.0) -> np.ndarray:
    """
    Compute Error Level Analysis map for a PIL Image.

    Args:
        image   — PIL Image (RGB)
        quality — JPEG re-compression quality (lower = more aggressive)
        scale   — amplification factor for the difference image

    Returns:
        ela_array — (H, W, 3) uint8 numpy array, values clipped to [0, 255]
    """
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.array(image, dtype=np.float32)
    recomp_arr = np.array(recompressed, dtype=np.float32)

    ela = np.abs(orig_arr - recomp_arr) * scale
    ela = np.clip(ela, 0, 255).astype(np.uint8)
    return ela


# =============================================================================
# SECTION 4: CASIA V2.0 DATASET
# =============================================================================
# Expected folder layout after extraction:
#   /content/data/casia_v2/
#       Au/        — authentic images (no mask needed; mask = all zeros)
#       Tp/        — tampered images
#       masks/     — binary PNG masks for Tp/ images
#                    (white = tampered region, black = authentic)
#
# Naming convention for masks varies across CASIA releases.
# This loader tries three strategies to locate each mask.
# =============================================================================

VALID_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class CASIALocalizationDataset(Dataset):
    """
    Dataset for CASIA v2.0 pixel-level manipulation localization.

    Each sample returns:
        image_6ch — (6, H, W) float32 tensor: [RGB | ELA]
        mask      — (1, H, W) float32 tensor: 0=authentic, 1=tampered

    Authentic images (Au/) get an all-zero mask.
    Tampered images  (Tp/) use the corresponding mask from masks/.
    """

    def __init__(self, root_dir: str, transform=None, ela_quality: int = ELA_QUALITY):
        self.root_dir    = root_dir
        self.transform   = transform
        self.ela_quality = ela_quality
        self.samples     = []   # list of (image_path, mask_path_or_None, label)

        au_dir   = self._find_subdir(root_dir, "Au")
        tp_dir   = self._find_subdir(root_dir, "Tp")
        mask_dir = self._find_subdir(root_dir, "masks")

        # Authentic images — mask = None (all zeros)
        if au_dir:
            for dirpath, _, fnames in os.walk(au_dir):
                for f in fnames:
                    if f.lower().endswith(VALID_IMG_EXT):
                        self.samples.append((os.path.join(dirpath, f), None, 0))

        # Tampered images — locate corresponding mask
        if tp_dir:
            for dirpath, _, fnames in os.walk(tp_dir):
                for f in fnames:
                    if not f.lower().endswith(VALID_IMG_EXT):
                        continue
                    img_path  = os.path.join(dirpath, f)
                    mask_path = self._find_mask(f, mask_dir)
                    self.samples.append((img_path, mask_path, 1))

        print(f"  [CASIALocalization] {len(self.samples)} samples | "
              f"authentic={sum(1 for _,_,l in self.samples if l==0)} | "
              f"tampered={sum(1 for _,_,l in self.samples if l==1)}")

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _find_subdir(root: str, name: str) -> str:
        """Locate a named subdirectory, searching one level deep."""
        direct = os.path.join(root, name)
        if os.path.isdir(direct):
            return direct
        for entry in os.scandir(root):
            if entry.is_dir() and entry.name == name:
                return entry.path
            if entry.is_dir():
                candidate = os.path.join(entry.path, name)
                if os.path.isdir(candidate):
                    return candidate
        return ""

    @staticmethod
    def _find_mask(img_filename: str, mask_dir: str) -> str:
        """
        Try multiple naming strategies to locate a mask for a Tp image.
        Returns full path string, or "" if not found.
        """
        if not mask_dir:
            return ""
        stem = os.path.splitext(img_filename)[0]

        candidates = [
            f"{stem}.png",
            f"{stem}_gt.png",
            f"{stem}_mask.png",
            # CASIA uses 'tp_' prefix in some releases → strip it
            f"{stem.replace('Tp_', '')}.png",
            f"{stem.lower()}.png",
        ]
        for cand in candidates:
            full = os.path.join(mask_dir, cand)
            if os.path.isfile(full):
                return full

        # Walk the mask directory as a last resort
        stem_lower = stem.lower()
        for dirpath, _, fnames in os.walk(mask_dir):
            for mf in fnames:
                if os.path.splitext(mf)[0].lower() == stem_lower:
                    return os.path.join(dirpath, mf)
        return ""

    # ── Dataset API ───────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path, label = self.samples[idx]

        # Load image
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception:
            pil_img = Image.fromarray(
                np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            )

        img_arr = np.array(pil_img)   # (H, W, 3) uint8

        # Compute ELA
        ela_arr = compute_ela(pil_img, quality=self.ela_quality)   # (H, W, 3) uint8

        # Concatenate RGB + ELA along channel axis → (H, W, 6)
        combined = np.concatenate([img_arr, ela_arr], axis=2).astype(np.float32)

        # Load mask
        if mask_path and os.path.isfile(mask_path):
            try:
                mask_pil = Image.open(mask_path).convert("L")   # grayscale
                mask_arr = (np.array(mask_pil) > 127).astype(np.float32)  # binary
            except Exception:
                mask_arr = np.zeros(img_arr.shape[:2], dtype=np.float32)
        else:
            mask_arr = np.zeros(img_arr.shape[:2], dtype=np.float32)

        # Apply spatial transforms (albumentations)
        if self.transform is not None:
            augmented = self.transform(image=img_arr, mask=mask_arr)
            img_t  = augmented["image"]   # tensor (3, H, W) from RGB only
            mask_t = augmented["mask"]    # tensor (H, W)

            # Re-compute ELA on the augmented RGB image and concatenate
            aug_pil  = Image.fromarray(
                (img_t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            )
            ela_aug  = compute_ela(aug_pil, quality=self.ela_quality)
            ela_t    = torch.from_numpy(ela_aug.transpose(2, 0, 1)).float() / 255.0

            image_6ch = torch.cat([img_t, ela_t], dim=0)   # (6, H, W)
            mask_out  = mask_t.unsqueeze(0)                 # (1, H, W)
        else:
            # Manual resize if no transform
            pil_resize  = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            img_r       = np.array(pil_resize).astype(np.float32) / 255.0
            ela_r       = compute_ela(pil_resize, quality=self.ela_quality).astype(np.float32) / 255.0
            img_t       = torch.from_numpy(img_r.transpose(2, 0, 1))
            ela_t       = torch.from_numpy(ela_r.transpose(2, 0, 1))
            image_6ch   = torch.cat([img_t, ela_t], dim=0)

            mask_pil2   = Image.fromarray((mask_arr * 255).astype(np.uint8))
            mask_pil2   = mask_pil2.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
            mask_out    = torch.from_numpy(
                (np.array(mask_pil2) > 127).astype(np.float32)
            ).unsqueeze(0)

        return image_6ch, mask_out


# =============================================================================
# SECTION 5: MODEL — 6-CHANNEL ELA U-NET
# =============================================================================
# Uses segmentation_models_pytorch (smp) Unet with ResNet34 encoder.
# The encoder expects 3-channel input. We patch the first conv layer
# to accept 6 channels by initialising the extra 3 channels with zeros
# (the original 3 pretrained channels are preserved).
# =============================================================================

class ELAUNet(nn.Module):
    """
    6-channel U-Net for binary manipulation mask prediction.

    Architecture:
        Encoder : ResNet34 (pretrained on ImageNet)
        Decoder : smp default UNet decoder with skip connections
        Head    : Conv → 1 logit map (sigmoid applied at inference)

    Input  : (B, 6, H, W) — channels 0:3 = RGB, channels 3:6 = ELA
    Output : (B, 1, H, W) — raw logits
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        encoder_weights = "imagenet" if pretrained else None
        self.unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=encoder_weights,
            in_channels=3,             # build with 3, then patch to 6
            classes=1,
            activation=None,           # raw logits
        )

        # ── Patch first conv to accept 6 channels ────────────────────────
        old_conv = self.unet.encoder.model.conv1      # original (64, 3, 7, 7)
        new_conv = nn.Conv2d(
            6, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            # Copy pretrained weights for first 3 channels
            new_conv.weight[:, :3, :, :] = old_conv.weight
            # Initialise extra 3 channels (ELA) to zero → graceful start
            new_conv.weight[:, 3:, :, :] = 0.0

        self.unet.encoder.model.conv1 = new_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x — (B, 6, H, W)
        Returns:
            logits — (B, 1, H, W)
        """
        return self.unet(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Run forward pass and threshold to binary mask."""
        with torch.no_grad():
            logits = self.forward(x)
        return (torch.sigmoid(logits) >= threshold).float()

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# =============================================================================
# SECTION 6: LOSS FUNCTIONS
# =============================================================================

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    Loss = 1 - Dice
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat   = probs.view(-1)
        targets_flat = targets.view(-1)
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (probs_flat.sum() + targets_flat.sum() + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """0.5 * BCEWithLogitsLoss  +  0.5 * DiceLoss"""
    def __init__(self):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)


# =============================================================================
# SECTION 7: METRICS
# =============================================================================

def mean_iou(preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute mean IoU over a batch of binary predictions.
    preds / targets: (N, 1, H, W) numpy arrays with values in [0, 1].
    """
    p = (preds  >= threshold).astype(np.float32).reshape(len(preds), -1)
    t = (targets >= threshold).astype(np.float32).reshape(len(targets), -1)

    intersection = (p * t).sum(axis=1)
    union        = p.sum(axis=1) + t.sum(axis=1) - intersection
    iou_per      = np.where(union > 0, intersection / (union + 1e-8), 1.0)
    return float(iou_per.mean())


def pixel_f1(preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    """Pixel-level F1 over a batch. Flattens all pixels to a 1-D array."""
    p = (preds  >= threshold).astype(np.uint8).ravel()
    t = (targets >= threshold).astype(np.uint8).ravel()
    return float(f1_score(t, p, zero_division=0))


# =============================================================================
# SECTION 8: DATALOADERS
# =============================================================================

def _extract_casia_if_needed():
    if os.path.isdir(CASIA_DIR) and len(os.listdir(CASIA_DIR)) > 0:
        print(f"  [CASIA] Already at {CASIA_DIR}")
        return
    if not os.path.isfile(CASIA_ZIP_PATH):
        raise FileNotFoundError(
            f"CASIA zip not found at {CASIA_ZIP_PATH}\n"
            f"Upload {CASIA_ZIP_NAME} to Drive → MyDrive/DeepProvenance/"
        )
    os.makedirs(CASIA_DIR, exist_ok=True)
    print(f"  [CASIA] Extracting → {CASIA_DIR} ...")
    with zipfile.ZipFile(CASIA_ZIP_PATH, "r") as zf:
        zf.extractall(CASIA_DIR)
    print("  [CASIA] Done.")


def _save_checkpoint(state: dict, local_path: str, drive_path: str) -> bool:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    torch.save(state, local_path)
    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(drive_path), exist_ok=True)
        shutil.copy2(local_path, drive_path)
        return True
    return False


def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = 2,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = SEED,
):
    """
    Build train/val/test DataLoaders from CASIA v2.0.

    Augmentation (train only):
        RandomResizedCrop, HorizontalFlip, VerticalFlip, Rotate,
        RandomBrightnessContrast — all applied jointly to image + mask.
    Val/Test: Resize only.

    Returns: train_loader, val_loader, test_loader
    """
    _extract_casia_if_needed()

    train_aug = A.Compose([
        A.RandomResizedCrop(height=IMAGE_SIZE, width=IMAGE_SIZE, scale=(0.7, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, p=0.4),
        A.RandomBrightnessContrast(p=0.4),
        A.GaussNoise(var_limit=(5, 30), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_aug = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    full_ds = CASIALocalizationDataset(CASIA_DIR, transform=None)
    n       = len(full_ds)
    n_test  = int(n * test_split)
    n_val   = int(n * val_split)
    n_train = n - n_val - n_test

    gen = torch.Generator().manual_seed(seed)
    train_sub, val_sub, test_sub = random_split(full_ds, [n_train, n_val, n_test], generator=gen)

    class _AugSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset    = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img_path, mask_path, label = self.subset.dataset.samples[
                self.subset.indices[idx]
            ]
            try:
                pil_img = Image.open(img_path).convert("RGB")
            except Exception:
                pil_img = Image.fromarray(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

            img_arr = np.array(pil_img)

            if mask_path and os.path.isfile(mask_path):
                try:
                    mask_arr = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.float32)
                except Exception:
                    mask_arr = np.zeros(img_arr.shape[:2], dtype=np.float32)
            else:
                mask_arr = np.zeros(img_arr.shape[:2], dtype=np.float32)

            aug      = self.transform(image=img_arr, mask=mask_arr)
            img_t    = aug["image"]    # (3, H, W)
            mask_t   = aug["mask"]     # (H, W)

            aug_pil  = Image.fromarray(
                (img_t.permute(1,2,0).numpy() * 255).clip(0,255).astype(np.uint8)
            )
            ela_arr  = compute_ela(aug_pil).astype(np.float32) / 255.0
            ela_t    = torch.from_numpy(ela_arr.transpose(2, 0, 1))
            image_6  = torch.cat([img_t, ela_t], dim=0)
            return image_6, mask_t.unsqueeze(0)

    train_ds = _AugSubset(train_sub, train_aug)
    val_ds   = _AugSubset(val_sub,   val_aug)
    test_ds  = _AugSubset(test_sub,  val_aug)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kw)

    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")
    return train_loader, val_loader, test_loader


# =============================================================================
# SECTION 9: TRAINING LOOP — train_model()
# =============================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = NUM_EPOCHS,
    lr: float = LR,
    patience: int = PATIENCE,
    local_ckpt: str = BEST_CKPT_LOCAL,
    drive_ckpt: str = BEST_CKPT_DRIVE,
) -> dict:
    """
    Train ELA U-Net with mixed precision, ReduceLROnPlateau scheduler,
    and early stopping on val mean IoU.

    Prints each epoch:
        Epoch X/25 | Loss: X.XXXX | Val Loss: X.XXXX | Val IoU: X.XXXX | Saved: YES/NO

    Returns history dict: {train_loss, val_loss, val_iou, best_epoch}
    """
    model.to(device)
    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, verbose=True
    )
    scaler = GradScaler()

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "best_epoch": 0}
    best_iou        = 0.0
    epochs_no_improv = 0

    print("\n" + "=" * 60)
    print("  Training ELA U-Net — Module 2")
    print(f"  Epochs: {num_epochs}  |  LR: {lr}  |  Patience: {patience}")
    print("=" * 60)

    for epoch in range(1, num_epochs + 1):

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        n_batches    = 0

        bar = tqdm(train_loader, desc=f"Ep {epoch:02d}/{num_epochs} [Train]",
                   leave=False, dynamic_ncols=True)

        for images, masks in bar:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device,  non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(images)
                loss   = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            n_batches    += 1
            bar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        avg_train_loss = running_loss / max(n_batches, 1)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss   = 0.0
        all_preds  = []
        all_masks  = []

        with torch.no_grad():
            for images, masks in tqdm(val_loader,
                                      desc=f"Ep {epoch:02d}/{num_epochs} [Val]  ",
                                      leave=False, dynamic_ncols=True):
                images = images.to(device, non_blocking=True)
                masks  = masks.to(device,  non_blocking=True)

                with autocast():
                    logits = model(images)
                    loss   = criterion(logits, masks)

                val_loss  += loss.item()
                probs      = torch.sigmoid(logits).cpu().numpy()
                masks_np   = masks.cpu().numpy()
                all_preds.append(probs)
                all_masks.append(masks_np)

        avg_val_loss = val_loss / max(len(val_loader), 1)
        all_preds_np = np.concatenate(all_preds,  axis=0)
        all_masks_np = np.concatenate(all_masks,  axis=0)
        val_iou      = mean_iou(all_preds_np, all_masks_np)

        scheduler.step(val_iou)

        # ── Checkpoint ────────────────────────────────────────────────────
        saved = False
        if val_iou > best_iou:
            best_iou        = val_iou
            epochs_no_improv = 0
            history["best_epoch"] = epoch
            state = {
                "epoch":               epoch,
                "model_state_dict":    model.state_dict(),
                "optimizer_state_dict":optimizer.state_dict(),
                "val_iou":             val_iou,
                "val_loss":            avg_val_loss,
            }
            _save_checkpoint(state, local_ckpt, drive_ckpt)
            saved = True
        else:
            epochs_no_improv += 1

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_iou"].append(val_iou)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | "
            f"Saved: {'YES' if saved else 'NO '} | "
            f"Best IoU: {best_iou:.4f}"
        )

        if epochs_no_improv >= patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs).")
            break

    print("\n" + "=" * 60)
    print(f"  Training complete. Best Val IoU: {best_iou:.4f} "
          f"(epoch {history['best_epoch']})")
    print("=" * 60)
    return history


# =============================================================================
# SECTION 10: EVALUATION — evaluate_model()
# =============================================================================

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    checkpoint_path: str = BEST_CKPT_LOCAL,
) -> dict:
    """
    Load best checkpoint and evaluate on the test set.
    Reports: Mean IoU, pixel F1.
    """
    print("\n" + "=" * 60)
    print("  Evaluation — Module 2")
    print("=" * 60)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train_model() first."
        )

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print(f"  Loaded: epoch={state.get('epoch','?')}  "
          f"val_iou={state.get('val_iou', float('nan')):.4f}")

    model.to(device)
    model.eval()

    all_preds = []
    all_masks = []

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="  Evaluating", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)
            with autocast():
                logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(probs)
            all_masks.append(masks.numpy())

    all_preds_np = np.concatenate(all_preds, axis=0)
    all_masks_np = np.concatenate(all_masks, axis=0)

    iou  = mean_iou(all_preds_np, all_masks_np)
    pf1  = pixel_f1(all_preds_np, all_masks_np)

    print(f"\n  Test Mean IoU  : {iou:.4f}")
    print(f"  Test Pixel F1  : {pf1:.4f}")

    return {"mean_iou": float(iou), "pixel_f1": float(pf1)}


# =============================================================================
# SECTION 11: VISUALIZATION — save_visualization()
# =============================================================================

def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalisation for display. Returns HWC uint8."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = tensor.permute(1, 2, 0).numpy()
    img  = (img * std + mean).clip(0, 1)
    return (img * 255).astype(np.uint8)


def save_visualization(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    local_path: str = VIZ_LOCAL,
    drive_path: str = VIZ_DRIVE,
    n_samples: int = 4,
):
    """
    Save a grid of n_samples rows × 4 columns:
        Col 1: Original RGB image
        Col 2: ELA map (channels 3-5 of the 6-ch input)
        Col 3: Ground-truth mask
        Col 4: Predicted mask (sigmoid > 0.5)
    """
    model.eval()

    images_collected = []
    masks_gt         = []
    masks_pred       = []
    ela_collected    = []

    with torch.no_grad():
        for batch_imgs, batch_masks in test_loader:
            batch_imgs_dev = batch_imgs.to(device)
            with autocast():
                logits = model(batch_imgs_dev)
            preds = (torch.sigmoid(logits) >= 0.5).float().cpu()

            for i in range(min(len(batch_imgs), n_samples - len(images_collected))):
                images_collected.append(batch_imgs[i, :3])   # RGB channels
                ela_collected.append(batch_imgs[i, 3:])       # ELA channels
                masks_gt.append(batch_masks[i, 0])
                masks_pred.append(preds[i, 0])

            if len(images_collected) >= n_samples:
                break

    n  = len(images_collected)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = [axes]

    col_titles = ["Original RGB", "ELA Map", "Ground Truth Mask", "Predicted Mask"]
    for col_idx, title in enumerate(col_titles):
        axes[0][col_idx].set_title(title, fontsize=12, fontweight="bold")

    for row, (rgb, ela, gt, pred) in enumerate(
        zip(images_collected, ela_collected, masks_gt, masks_pred)
    ):
        rgb_np  = _denormalize(rgb)
        ela_np  = ela.permute(1, 2, 0).numpy().clip(0, 1)
        gt_np   = gt.numpy()
        pred_np = pred.numpy()

        axes[row][0].imshow(rgb_np)
        axes[row][0].axis("off")

        axes[row][1].imshow(ela_np)
        axes[row][1].axis("off")

        axes[row][2].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
        axes[row][2].axis("off")

        axes[row][3].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
        axes[row][3].axis("off")

    fig.suptitle("DeepProvenance — Module 2: ELA U-Net Predictions", fontsize=14, y=1.01)
    fig.tight_layout()

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    fig.savefig(local_path, dpi=150, bbox_inches="tight")
    print(f"  Visualization saved : {local_path}")
    plt.close(fig)

    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(drive_path), exist_ok=True)
        shutil.copy2(local_path, drive_path)
        print(f"  Drive copy          : {drive_path}")


# =============================================================================
# SECTION 12: main()
# =============================================================================

def main():
    """
    Full Module 2 pipeline:
      1. GPU check
      2. Extract CASIA v2.0 from Drive zip
      3. Build DataLoaders
      4. Build 6-channel ELA U-Net
      5. Train (25 epochs, AMP, early stopping)
      6. Evaluate (Mean IoU, pixel F1)
      7. Save visualization grid
      8. Print final summary

    Run with: !python colab_train_module2.py
    """
    t_start = time.time()

    print("\n" + "=" * 60)
    print("  DeepProvenance — Module 2")
    print("  ELA U-Net Manipulation Localization")
    print("=" * 60)

    # 1. GPU
    device = check_gpu()

    # 2. Directories
    for d in [LOCAL_CKPT_DIR, DATA_DIR, CASIA_DIR]:
        os.makedirs(d, exist_ok=True)

    if os.path.isdir('/content/drive'):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print(f"  Drive mounted : {DRIVE_PATH}")
    else:
        print("  Drive NOT mounted — local save only.")
        print("  Mount with: from google.colab import drive; drive.mount('/content/drive')")

    # 3. Data
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE, num_workers=2
    )

    # 4. Model
    print("\n" + "=" * 60)
    print("  Building Model")
    print("=" * 60)
    model  = ELAUNet(pretrained=True)
    params = model.count_parameters()
    print(f"  Architecture : ResNet34 U-Net (6-ch input)")
    print(f"  Total params : {params['total']:,}")
    print(f"  Trainable    : {params['trainable']:,}")

    # 5. Train
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=NUM_EPOCHS,
        lr=LR,
        patience=PATIENCE,
        local_ckpt=BEST_CKPT_LOCAL,
        drive_ckpt=BEST_CKPT_DRIVE,
    )

    # 6. Evaluate
    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        checkpoint_path=BEST_CKPT_LOCAL,
    )

    # 7. Visualize
    save_visualization(
        model=model,
        test_loader=test_loader,
        device=device,
        local_path=VIZ_LOCAL,
        drive_path=VIZ_DRIVE,
        n_samples=4,
    )

    # 8. Summary
    t_elapsed = time.time() - t_start
    h, rem    = divmod(int(t_elapsed), 3600)
    m, s      = divmod(rem, 60)
    best_iou  = max(history["val_iou"]) if history["val_iou"] else float("nan")

    # Save history JSON
    history_path = f'{LOCAL_CKPT_DIR}/module2_history.json'
    with open(history_path, "w") as f:
        json.dump({"history": history, "metrics": metrics}, f, indent=2)
    if os.path.isdir('/content/drive'):
        shutil.copy2(history_path, f'{CHECKPOINT_DIR}/module2_history.json')

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY — DeepProvenance Module 2")
    print("=" * 60)
    print(f"  Total time       : {h:02d}h {m:02d}m {s:02d}s")
    print(f"  Best Val IoU     : {best_iou:.4f}  (epoch {history['best_epoch']}/{NUM_EPOCHS})")
    print(f"  Test Mean IoU    : {metrics['mean_iou']:.4f}")
    print(f"  Test Pixel F1    : {metrics['pixel_f1']:.4f}")
    print()
    print(f"  Checkpoint (local): {BEST_CKPT_LOCAL}")
    if os.path.isdir('/content/drive'):
        print(f"  Checkpoint (Drive): {BEST_CKPT_DRIVE}")
        print(f"  Visualization     : {VIZ_DRIVE}")
        print(f"  History JSON      : {CHECKPOINT_DIR}/module2_history.json")
    print()
    print("  ─────────────────────────────────────────────────────")
    print("  Next step:")
    print("  Download ela_unet_best.pth to your local")
    print("  DeepProvenance/checkpoints/ folder")
    print("  ─────────────────────────────────────────────────────")
    print("=" * 60)
    print("  Module 2 complete.")
    print("=" * 60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
