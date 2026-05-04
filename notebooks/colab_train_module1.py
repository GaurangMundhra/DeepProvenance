# =============================================================================
# DeepProvenance - Module 1: Dual Stream CNN + FFT Classifier
# Colab Training Script (run with: !python colab_train_module1.py)
# GPU: Google Colab T4
# Framework: PyTorch with Mixed Precision
# =============================================================================

# =============================================================================
# SECTION 1: IMPORTS AND PATH VARIABLES
# =============================================================================

import sys
import os
import subprocess

# ---------------------------------------------------------------------------
# Install missing packages
# ---------------------------------------------------------------------------
def pip_install(*packages):
    for pkg in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import timm
except ImportError:
    pip_install("timm")
    import timm

try:
    import sklearn
except ImportError:
    pip_install("scikit-learn")

try:
    from tqdm import tqdm
except ImportError:
    pip_install("tqdm")
    from tqdm import tqdm

# Core imports
import math
import time
import shutil
import zipfile
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

# ---------------------------------------------------------------------------
# Path Variables — edit these if your Drive layout differs
# ---------------------------------------------------------------------------
DRIVE_PATH      = '/content/drive/MyDrive/DeepProvenance'
CHECKPOINT_DIR  = f'{DRIVE_PATH}/checkpoints'
DATA_DIR        = '/content/data'
PROJECT_DIR     = '/content/DeepProvenance'

CIFAKE_DIR      = f'{DATA_DIR}/cifake'
CASIA_DIR       = f'{DATA_DIR}/casia'
CASIA_ZIP_NAME  = 'CASIA2.zip'          # filename you uploaded to Drive
CASIA_ZIP_PATH  = f'{DRIVE_PATH}/{CASIA_ZIP_NAME}'

LOCAL_CKPT_DIR  = f'{PROJECT_DIR}/checkpoints'
BEST_CKPT_LOCAL = f'{LOCAL_CKPT_DIR}/module1_best.pth'
BEST_CKPT_DRIVE = f'{CHECKPOINT_DIR}/module1_best.pth'
CONFUSION_PNG   = f'{LOCAL_CKPT_DIR}/confusion_matrix.png'

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_EPOCHS      = 30
BATCH_SIZE      = 32
LR              = 3e-4
WEIGHT_DECAY    = 1e-4
PATIENCE        = 5           # early stopping
IMAGE_SIZE      = 224
NUM_CLASSES     = 2           # real vs fake / authentic vs tampered
SEED            = 42
EFFICIENTNET_ID = 'efficientnet_b4'

torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# SECTION 2: GPU CHECK
# =============================================================================

def check_gpu():
    """Verify CUDA is available; exit with a clear message if not."""
    if not torch.cuda.is_available():
        print("=" * 60)
        print("  ERROR: No GPU detected.")
        print("  Go to Runtime → Change runtime type → GPU (T4)")
        print("  Then re-run this script.")
        print("=" * 60)
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    total_mem   = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"  GPU : {device_name}")
    print(f"  VRAM: {total_mem:.1f} GB")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  PyTorch: {torch.__version__}")
    return torch.device("cuda")


# =============================================================================
# SECTION 3: DUAL-STREAM MODEL DEFINITION
# =============================================================================
#
# Architecture Overview:
#   Stream A — EfficientNet-B4 (spatial / RGB features)
#   Stream B — FFT CNN         (frequency domain features)
#   Fusion   — Learned attention gate that weights stream A vs B
#   Head     — Linear classifier → NUM_CLASSES
#
# Input shape: (B, 3, 224, 224)   float32, ImageNet-normalised
# =============================================================================


# ---------------------------------------------------------------------------
# Helper: extract FFT magnitude spectrum from a batch of images
# ---------------------------------------------------------------------------
class FFTMagnitude(nn.Module):
    """
    Differentiable layer that converts a spatial image tensor into a
    log-magnitude FFT spectrum.

    Steps:
      1. Convert RGB → grayscale luminance  (B, 1, H, W)
      2. 2-D FFT → shift zero-freq to centre
      3. log(1 + |F|) → normalise to [0, 1]
      4. Replicate to 3 channels so a standard Conv2d backbone can consume it
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)  — values in ImageNet-normalised range
        # Grayscale: ITU-R BT.601 luma weights
        gray = (0.2989 * x[:, 0:1] +
                0.5870 * x[:, 1:2] +
                0.1140 * x[:, 2:3])          # (B, 1, H, W)

        # 2-D real FFT  (torch.fft.rfft2 returns one-sided spectrum)
        f    = torch.fft.fft2(gray)          # (B, 1, H, W) complex
        f    = torch.fft.fftshift(f, dim=(-2, -1))
        mag  = torch.abs(f)                  # magnitude
        mag  = torch.log1p(mag)              # log-compress

        # Normalise per sample to [0, 1]
        b    = mag.size(0)
        mn   = mag.view(b, -1).min(dim=1).values.view(b, 1, 1, 1)
        mx   = mag.view(b, -1).max(dim=1).values.view(b, 1, 1, 1)
        mag  = (mag - mn) / (mx - mn + 1e-8)

        # Replicate to 3 channels
        mag  = mag.expand(-1, 3, -1, -1)     # (B, 3, H, W)
        return mag


# ---------------------------------------------------------------------------
# Stream B: FFT CNN
# A lightweight 4-layer conv net that operates on the frequency map
# ---------------------------------------------------------------------------
class FFTStream(nn.Module):
    """
    4-layer CNN that extracts discriminative features from the
    log-magnitude FFT spectrum.

    Layer layout:
      Conv(3→32,  k=7, s=2)  → BN → ReLU  |  112×112
      Conv(32→64, k=5, s=2)  → BN → ReLU  |   56×56
      Conv(64→128,k=3, s=2)  → BN → ReLU  |   28×28
      Conv(128→256,k=3,s=2)  → BN → ReLU  |   14×14
      AdaptiveAvgPool → (B, 256)
    """

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.fft_layer = FFTMagnitude()
        self.net = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Layer 3
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # Layer 4
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            # Global pool
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self.fft_layer(x)          # (B, 3, H, W)
        feat = self.net(spec)             # (B, out_dim, 1, 1)
        return feat.view(feat.size(0), -1)  # (B, out_dim)


# ---------------------------------------------------------------------------
# Attention Fusion Gate
# Learns a per-sample scalar weight α ∈ [0,1] to blend stream A and B
# ---------------------------------------------------------------------------
class AttentionFusion(nn.Module):
    """
    Learns to weight Stream A (spatial) vs Stream B (spectral).

    Given feature vectors f_a (dim_a,) and f_b (dim_b,):
      1. Project both to a shared hidden dim
      2. Concatenate projected vectors
      3. MLP → scalar gate α
      4. output = α * f_a_proj  +  (1-α) * f_b_proj

    Returns the fused vector and α for interpretability logging.
    """

    def __init__(self, dim_a: int, dim_b: int, hidden: int = 512, out_dim: int = 512):
        super().__init__()
        self.proj_a = nn.Linear(dim_a, hidden, bias=False)
        self.proj_b = nn.Linear(dim_b, hidden, bias=False)

        # Gate network: takes concatenated projections → scalar α
        self.gate = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

        # Optional output projection to a fixed out_dim
        self.out_proj = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.ReLU(inplace=True),
        )

        self.out_dim = out_dim

    def forward(self, f_a: torch.Tensor, f_b: torch.Tensor):
        pa = self.proj_a(f_a)             # (B, hidden)
        pb = self.proj_b(f_b)             # (B, hidden)

        alpha = self.gate(torch.cat([pa, pb], dim=1))   # (B, 1)
        fused = alpha * pa + (1.0 - alpha) * pb         # (B, hidden)
        out   = self.out_proj(fused)                    # (B, out_dim)
        return out, alpha.squeeze(1)      # out: (B, out_dim), alpha: (B,)


# ---------------------------------------------------------------------------
# Full Dual-Stream Model
# ---------------------------------------------------------------------------
class DualStreamClassifier(nn.Module):
    """
    Dual-Stream CNN + FFT Classifier for image forgery / AI-image detection.

    Stream A : EfficientNet-B4 (timm, pretrained on ImageNet-1k)
               Features extracted from the penultimate pooled layer.
               Feature dim = 1792 (B4 default).

    Stream B : FFTStream — custom 4-layer CNN on log-magnitude spectrum.
               Feature dim = 256.

    Fusion   : AttentionFusion — learned gate blending streams A and B.
               Output dim = 512.

    Head     : Dropout(0.4) → Linear(512, NUM_CLASSES)
    """

    # EfficientNet-B4 penultimate feature dim (before classifier head)
    EFFICIENT_DIM = 1792

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()

        # ── Stream A: EfficientNet-B4 ────────────────────────────────────
        self.efficientnet = timm.create_model(
            EFFICIENTNET_ID,
            pretrained=pretrained,
            num_classes=0,          # remove built-in classifier head
            global_pool='avg',      # returns (B, 1792)
        )

        # ── Stream B: FFT CNN ────────────────────────────────────────────
        self.fft_stream = FFTStream(out_dim=256)

        # ── Fusion ───────────────────────────────────────────────────────
        self.fusion = AttentionFusion(
            dim_a=self.EFFICIENT_DIM,
            dim_b=256,
            hidden=512,
            out_dim=512,
        )

        # ── Classifier Head ──────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x — (B, 3, H, W) ImageNet-normalised tensor

        Returns dict with:
            logits — (B, num_classes)
            alpha  — (B,) attention weight for stream A  [0=spectral, 1=spatial]
            feat_a — (B, 1792) EfficientNet features
            feat_b — (B, 256)  FFT features
        """
        # Stream A
        feat_a = self.efficientnet(x)         # (B, 1792)

        # Stream B
        feat_b = self.fft_stream(x)           # (B, 256)

        # Fusion
        fused, alpha = self.fusion(feat_a, feat_b)   # (B, 512), (B,)

        # Classify
        logits = self.head(fused)             # (B, num_classes)

        return {
            "logits": logits,
            "alpha":  alpha,
            "feat_a": feat_a,
            "feat_b": feat_b,
        }

    def freeze_backbone(self):
        """Freeze EfficientNet weights (useful for warm-up epochs)."""
        for param in self.efficientnet.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all weights for full fine-tuning."""
        for param in self.efficientnet.parameters():
            param.requires_grad = True

    def count_parameters(self) -> dict:
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}



# =============================================================================
# SECTION 4: CIFAKE DATASET
# =============================================================================
# CIFAKE directory layout expected:
#   /content/data/cifake/
#       train/
#           REAL/   *.jpg
#           FAKE/   *.jpg
#       test/
#           REAL/   *.jpg
#           FAKE/   *.jpg
# Labels: REAL → 0, FAKE → 1
# =============================================================================

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    pip_install("albumentations")
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

from PIL import Image

# ImageNet normalisation constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def _build_train_aug(size: int = IMAGE_SIZE) -> A.Compose:
    """Albumentations augmentation pipeline for training."""
    return A.Compose([
        A.RandomResizedCrop(height=size, width=size, scale=(0.7, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.6),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def _build_val_aug(size: int = IMAGE_SIZE) -> A.Compose:
    """Deterministic resize + normalise for val/test."""
    return A.Compose([
        A.Resize(height=size, width=size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class CIFAKEDataset(Dataset):
    """
    PyTorch Dataset for CIFAKE.

    Scans REAL/ and FAKE/ sub-folders inside `root_dir`.
    Labels: REAL → 0, FAKE → 1.

    Args:
        root_dir  — path to train/ or test/ split folder
        transform — albumentations Compose pipeline (optional)
    """

    CLASS_TO_IDX = {"REAL": 0, "FAKE": 1}

    def __init__(self, root_dir: str, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.samples   = []   # list of (abs_path, label)

        for class_name, label in self.CLASS_TO_IDX.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"  [CIFAKEDataset] WARNING: missing folder {class_dir}")
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    self.samples.append((os.path.join(class_dir, fname), label))

        print(f"  [CIFAKEDataset] root={root_dir} | "
              f"samples={len(self.samples)} | "
              f"real={sum(1 for _,l in self.samples if l==0)} | "
              f"fake={sum(1 for _,l in self.samples if l==1)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = np.array(Image.open(path).convert("RGB"))   # HWC uint8

        if self.transform is not None:
            img = self.transform(image=img)["image"]      # CHW float32 tensor
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        return img, label


# =============================================================================
# SECTION 5: CASIA V2.0 DATASET
# =============================================================================
# Expected layout after extraction:
#   /content/data/casia_v2/
#       Au/     (authentic images — label 0)
#       Tp/     (tampered images  — label 1)
#
# The zip from Drive is extracted automatically in get_dataloaders().
# =============================================================================

CASIA_EXTRACT_DIR = f'{DATA_DIR}/casia_v2'


class CASIADataset(Dataset):
    """
    PyTorch Dataset for CASIA v2.0 image manipulation dataset.

    Folder layout:
        Au/  → authentic (label 0)
        Tp/  → tampered  (label 1)

    Args:
        root_dir  — path that contains Au/ and Tp/ sub-folders
        transform — albumentations Compose pipeline (optional)
    """

    CLASS_TO_IDX = {"Au": 0, "Tp": 1}

    VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    def __init__(self, root_dir: str, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.samples   = []

        for class_name, label in self.CLASS_TO_IDX.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                # CASIA sometimes nests one level deeper — walk recursively
                print(f"  [CASIADataset] WARNING: {class_dir} not found, scanning recursively")
                for dirpath, _, fnames in os.walk(root_dir):
                    if os.path.basename(dirpath) == class_name:
                        class_dir = dirpath
                        break

            if not os.path.isdir(class_dir):
                print(f"  [CASIADataset] ERROR: cannot locate {class_name}/ folder")
                continue

            for dirpath, _, fnames in os.walk(class_dir):
                for fname in fnames:
                    if fname.lower().endswith(self.VALID_EXT):
                        self.samples.append((os.path.join(dirpath, fname), label))

        print(f"  [CASIADataset] root={root_dir} | "
              f"samples={len(self.samples)} | "
              f"authentic={sum(1 for _,l in self.samples if l==0)} | "
              f"tampered={sum(1 for _,l in self.samples if l==1)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = np.array(Image.open(path).convert("RGB"))
        except Exception as e:
            # Corrupted file — return a blank image and keep training stable
            print(f"  [CASIADataset] bad file {path}: {e}")
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        if self.transform is not None:
            img = self.transform(image=img)["image"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        return img, label


# =============================================================================
# SECTION 6: get_dataloaders()
# =============================================================================

def _extract_casia_if_needed():
    """Extract CASIA zip from Drive if not yet extracted."""
    if os.path.isdir(CASIA_EXTRACT_DIR) and len(os.listdir(CASIA_EXTRACT_DIR)) > 0:
        print(f"  [CASIA] Already extracted at {CASIA_EXTRACT_DIR}")
        return

    if not os.path.isfile(CASIA_ZIP_PATH):
        raise FileNotFoundError(
            f"CASIA zip not found at {CASIA_ZIP_PATH}\n"
            f"Upload '{CASIA_ZIP_NAME}' to your Google Drive under "
            f"MyDrive/DeepProvenance/ and re-run."
        )

    os.makedirs(CASIA_EXTRACT_DIR, exist_ok=True)
    print(f"  [CASIA] Extracting {CASIA_ZIP_PATH} → {CASIA_EXTRACT_DIR} ...")
    with zipfile.ZipFile(CASIA_ZIP_PATH, "r") as zf:
        zf.extractall(CASIA_EXTRACT_DIR)
    print(f"  [CASIA] Extraction complete.")


def _download_cifake_if_needed():
    """Download CIFAKE from Kaggle if not yet present."""
    train_real = os.path.join(CIFAKE_DIR, "train", "REAL")
    if os.path.isdir(train_real) and len(os.listdir(train_real)) > 0:
        print(f"  [CIFAKE] Already present at {CIFAKE_DIR}")
        return

    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.isfile(kaggle_json):
        raise FileNotFoundError(
            "~/.kaggle/kaggle.json not found.\n"
            "Upload your Kaggle API token to Colab and place it at ~/.kaggle/kaggle.json"
        )

    try:
        import kaggle  # noqa: F401
    except ImportError:
        pip_install("kaggle")

    os.makedirs(CIFAKE_DIR, exist_ok=True)
    print("  [CIFAKE] Downloading from Kaggle ...")
    subprocess.check_call([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "birdy654/cifake-real-and-ai-generated-synthetic-images",
        "--unzip", "-p", CIFAKE_DIR,
    ])
    print("  [CIFAKE] Download complete.")


def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = 2,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = SEED,
):
    """
    Build train / val / test DataLoaders from combined CIFAKE + CASIA v2.

    Strategy:
      - CIFAKE  provides the train/ split directly; test/ used for final eval.
      - CASIA   has no predefined split → random 75/15/10 split applied here.
      - Both datasets are concatenated at each split level.
      - Augmentation: albumentations on train only; resize+normalise on val/test.

    Returns:
        train_loader, val_loader, test_loader  — DataLoader objects
    """
    print("\n" + "=" * 60)
    print("  Building DataLoaders")
    print("=" * 60)

    # ── Prepare raw data ──────────────────────────────────────────────────
    _download_cifake_if_needed()
    _extract_casia_if_needed()

    train_aug = _build_train_aug()
    val_aug   = _build_val_aug()

    # ── CIFAKE splits ─────────────────────────────────────────────────────
    cifake_train = CIFAKEDataset(os.path.join(CIFAKE_DIR, "train"), transform=train_aug)
    cifake_test  = CIFAKEDataset(os.path.join(CIFAKE_DIR, "test"),  transform=val_aug)

    # Carve a val set out of CIFAKE train
    n_val_cifake   = int(len(cifake_train) * val_split)
    n_train_cifake = len(cifake_train) - n_val_cifake
    cifake_train_ds, cifake_val_ds = random_split(
        cifake_train,
        [n_train_cifake, n_val_cifake],
        generator=torch.Generator().manual_seed(seed),
    )
    # Give val subset the val transform (Dataset wrapping hack)
    cifake_val_ds.dataset = CIFAKEDataset(
        os.path.join(CIFAKE_DIR, "train"), transform=val_aug
    )

    # ── CASIA splits ──────────────────────────────────────────────────────
    casia_full = CASIADataset(CASIA_EXTRACT_DIR, transform=None)  # transform set per split

    n_total = len(casia_full)
    n_test  = int(n_total * test_split)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val - n_test

    casia_train_ds, casia_val_ds, casia_test_ds = random_split(
        casia_full,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed),
    )

    # Wrap CASIA sub-splits with correct transforms
    class _TransformSubset(Dataset):
        """Applies an albumentations transform to a Subset's raw numpy images."""
        def __init__(self, subset, transform):
            self.subset    = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            try:
                img = np.array(Image.open(path).convert("RGB"))
            except Exception:
                img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            img = self.transform(image=img)["image"]
            return img, label

    casia_train_tf = _TransformSubset(casia_train_ds, train_aug)
    casia_val_tf   = _TransformSubset(casia_val_ds,   val_aug)
    casia_test_tf  = _TransformSubset(casia_test_ds,  val_aug)

    # ── Combine ───────────────────────────────────────────────────────────
    train_ds = ConcatDataset([cifake_train_ds, casia_train_tf])
    val_ds   = ConcatDataset([cifake_val_ds,   casia_val_tf])
    test_ds  = ConcatDataset([cifake_test,     casia_test_tf])

    print(f"  Train : {len(train_ds):,} samples")
    print(f"  Val   : {len(val_ds):,} samples")
    print(f"  Test  : {len(test_ds):,} samples")

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


# =============================================================================
# SECTION 7: TRAINING LOOP — train_model()
# =============================================================================

def _save_checkpoint(state: dict, local_path: str, drive_path: str):
    """Save checkpoint to local path and mirror to Drive."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    torch.save(state, local_path)

    drive_dir = os.path.dirname(drive_path)
    if os.path.isdir('/content/drive'):
        os.makedirs(drive_dir, exist_ok=True)
        shutil.copy2(local_path, drive_path)
        return True   # saved to Drive
    return False      # Drive not mounted; local save only


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = NUM_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    warmup_epochs: int = 3,
    local_ckpt: str = BEST_CKPT_LOCAL,
    drive_ckpt: str = BEST_CKPT_DRIVE,
) -> dict:
    """
    Full training loop with mixed precision and early stopping.

    Schedule:
      Epochs 1–warmup_epochs : backbone frozen, only new layers trained (warm-up)
      Epochs warmup_epochs+1 … : full fine-tune with cosine-annealing LR

    Args:
        model        — DualStreamClassifier on `device`
        train_loader — training DataLoader
        val_loader   — validation DataLoader
        device       — cuda device
        num_epochs   — maximum epochs (default 30)
        lr           — peak learning rate
        weight_decay — AdamW weight decay
        patience     — early stopping patience (epochs without val improvement)
        warmup_epochs— epochs to keep backbone frozen
        local_ckpt   — local path to save best .pth
        drive_ckpt   — Drive path to mirror best .pth

    Returns:
        history dict: {train_loss, val_loss, val_acc, best_epoch}
    """

    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = GradScaler()

    # ── Warm-up phase: freeze backbone, train head only ──────────────────
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay,
    )

    # Full-training scheduler (cosine, reset after warm-up)
    full_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs - warmup_epochs,
        eta_min=1e-6,
    )

    # ── History ──────────────────────────────────────────────────────────
    history = {
        "train_loss": [],
        "val_loss":   [],
        "val_acc":    [],
        "best_epoch": 0,
    }

    best_val_acc    = 0.0
    epochs_no_improv = 0

    print("\n" + "=" * 60)
    print("  Starting Training")
    print(f"  Epochs     : {num_epochs}")
    print(f"  Warm-up    : {warmup_epochs} epochs (backbone frozen)")
    print(f"  Batch size : {train_loader.batch_size}")
    print(f"  LR         : {lr}")
    print(f"  Patience   : {patience}")
    print("=" * 60)

    for epoch in range(1, num_epochs + 1):

        # ── Unfreeze backbone after warm-up ───────────────────────────────
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr / 5, weight_decay=weight_decay
            )
            full_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs - warmup_epochs,
                eta_min=1e-6,
            )
            print(f"\n  [Epoch {epoch}] Backbone UNFROZEN — full fine-tune begins")

        # ── Train one epoch ───────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        n_batches    = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{num_epochs} [Train]",
            leave=False,
            dynamic_ncols=True,
        )

        for images, labels in train_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                out    = model(images)
                loss   = criterion(out["logits"], labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            n_batches    += 1
            train_bar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        avg_train_loss = running_loss / max(n_batches, 1)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss    = 0.0
        correct     = 0
        total       = 0

        with torch.no_grad():
            for images, labels in tqdm(
                val_loader,
                desc=f"Epoch {epoch:02d}/{num_epochs} [Val]  ",
                leave=False,
                dynamic_ncols=True,
            ):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with autocast():
                    out  = model(images)
                    loss = criterion(out["logits"], labels)

                val_loss += loss.item()
                preds     = out["logits"].argmax(dim=1)
                correct  += (preds == labels).sum().item()
                total    += labels.size(0)

        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_acc      = 100.0 * correct / max(total, 1)

        # ── LR scheduler step ────────────────────────────────────────────
        if epoch > warmup_epochs:
            full_scheduler.step()

        # ── Checkpoint logic ──────────────────────────────────────────────
        saved = False
        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            epochs_no_improv = 0
            history["best_epoch"] = epoch

            state = {
                "epoch":      epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc":    val_acc,
                "val_loss":   avg_val_loss,
                "train_loss": avg_train_loss,
            }
            drive_ok = _save_checkpoint(state, local_ckpt, drive_ckpt)
            saved = True
        else:
            epochs_no_improv += 1

        # ── Log ───────────────────────────────────────────────────────────
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.2e} | "
            f"Saved: {'YES' if saved else 'NO '} | "
            f"Best: {best_val_acc:.2f}%"
        )

        # ── Early stopping ────────────────────────────────────────────────
        if epochs_no_improv >= patience:
            print(f"\n  Early stopping triggered after {patience} epochs without improvement.")
            print(f"  Best val accuracy: {best_val_acc:.2f}% at epoch {history['best_epoch']}")
            break

    print("\n" + "=" * 60)
    print(f"  Training complete.")
    print(f"  Best Val Acc : {best_val_acc:.2f}%  (epoch {history['best_epoch']})")
    print(f"  Checkpoint   : {local_ckpt}")
    if os.path.isdir('/content/drive'):
        print(f"  Drive mirror : {drive_ckpt}")
    print("=" * 60)

    return history


# =============================================================================
# SECTION 8: evaluate_model()
# =============================================================================

try:
    import seaborn as sns
except ImportError:
    pip_install("seaborn")
    import seaborn as sns


CONFUSION_DRIVE_PNG = f'{CHECKPOINT_DIR}/module1_confusion_matrix.png'
CLASS_NAMES         = ["Real / Authentic", "Fake / Tampered"]


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    checkpoint_path: str = BEST_CKPT_LOCAL,
    confusion_local: str = CONFUSION_PNG,
    confusion_drive: str = CONFUSION_DRIVE_PNG,
) -> dict:
    """
    Load best checkpoint, run on test set, compute and print full metrics,
    then save confusion matrix PNG locally and to Drive.

    Args:
        model           — DualStreamClassifier (architecture must match checkpoint)
        test_loader     — DataLoader for the held-out test set
        device          — cuda device
        checkpoint_path — path to best .pth file
        confusion_local — local save path for confusion matrix PNG
        confusion_drive — Drive save path for confusion matrix PNG

    Returns:
        metrics dict: {accuracy, f1_macro, f1_per_class, roc_auc}
    """
    print("\n" + "=" * 60)
    print("  Evaluation")
    print("=" * 60)

    # ── Load best checkpoint ──────────────────────────────────────────────
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train_model() first."
        )

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    ckpt_epoch   = state.get("epoch", "?")
    ckpt_val_acc = state.get("val_acc", float("nan"))
    print(f"  Loaded checkpoint: epoch={ckpt_epoch}  val_acc={ckpt_val_acc:.2f}%")

    model.to(device)
    model.eval()

    all_labels  = []
    all_preds   = []
    all_probs   = []   # softmax prob for class 1 (for ROC-AUC)

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="  Evaluating", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast():
                out = model(images)

            probs = torch.softmax(out["logits"], dim=1)   # (B, 2)
            preds = probs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())  # P(fake/tampered)

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    # ── Metrics ───────────────────────────────────────────────────────────
    accuracy   = accuracy_score(all_labels, all_preds)
    f1_macro   = f1_score(all_labels, all_preds, average="macro")
    f1_per_cls = f1_score(all_labels, all_preds, average=None)

    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        roc_auc = float("nan")   # only one class present in batch

    print(f"\n  Test Accuracy  : {accuracy * 100:.2f}%")
    print(f"  F1 (macro)     : {f1_macro:.4f}")
    for i, name in enumerate(CLASS_NAMES):
        f1_val = f1_per_cls[i] if i < len(f1_per_cls) else float("nan")
        print(f"  F1 [{name:>18s}] : {f1_val:.4f}")
    print(f"  ROC-AUC        : {roc_auc:.4f}")

    # ── Confusion matrix ──────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_title(
        f"DeepProvenance – Module 1 Confusion Matrix\n"
        f"Acc: {accuracy*100:.2f}%  |  F1: {f1_macro:.4f}  |  AUC: {roc_auc:.4f}",
        fontsize=11,
        pad=12,
    )
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)
    fig.tight_layout()

    # Save locally
    os.makedirs(os.path.dirname(confusion_local), exist_ok=True)
    fig.savefig(confusion_local, dpi=150, bbox_inches="tight")
    print(f"\n  Confusion matrix saved: {confusion_local}")
    plt.close(fig)

    # Mirror to Drive
    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(confusion_drive), exist_ok=True)
        shutil.copy2(confusion_local, confusion_drive)
        print(f"  Drive copy saved      : {confusion_drive}")
    else:
        print("  (Drive not mounted — confusion matrix not mirrored)")

    metrics = {
        "accuracy":     float(accuracy),
        "f1_macro":     float(f1_macro),
        "f1_per_class": {CLASS_NAMES[i]: float(v) for i, v in enumerate(f1_per_cls)},
        "roc_auc":      float(roc_auc),
    }

    print("\n  Evaluation complete.")
    return metrics


# =============================================================================
# SECTION 9: download_datasets()
# =============================================================================

def download_datasets():
    """
    One-stop helper that:
      1. Downloads CIFAKE via Kaggle API (skips if already present)
      2. Copies + extracts CASIA v2.0 zip from Google Drive (skips if present)
      3. Prints file counts so you can verify both datasets loaded correctly

    Pre-conditions (must be done manually before calling this):
      - Upload ~/.kaggle/kaggle.json (your Kaggle API key) to Colab
      - Upload CASIA2.zip to Google Drive → MyDrive/DeepProvenance/CASIA2.zip
      - Mount Drive: from google.colab import drive; drive.mount('/content/drive')
    """
    print("\n" + "=" * 60)
    print("  Dataset Download & Verification")
    print("=" * 60)

    # ── Step 1: CIFAKE via Kaggle ─────────────────────────────────────────
    print("\n  [1/2] CIFAKE")
    _download_cifake_if_needed()

    # Count files
    cifake_counts = {}
    for split in ("train", "test"):
        for cls in ("REAL", "FAKE"):
            d = os.path.join(CIFAKE_DIR, split, cls)
            n = len([f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]) \
                if os.path.isdir(d) else 0
            cifake_counts[f"{split}/{cls}"] = n

    print("  CIFAKE file counts:")
    for k, v in cifake_counts.items():
        print(f"    {k:>15s} : {v:,} images")

    total_cifake = sum(cifake_counts.values())
    print(f"    {'TOTAL':>15s} : {total_cifake:,} images")

    # ── Step 2: CASIA v2.0 from Drive ────────────────────────────────────
    print("\n  [2/2] CASIA v2.0")
    _extract_casia_if_needed()

    # Count files
    casia_counts = {}
    for cls in ("Au", "Tp"):
        cls_dir = os.path.join(CASIA_EXTRACT_DIR, cls)
        n = 0
        if os.path.isdir(cls_dir):
            for dirpath, _, fnames in os.walk(cls_dir):
                n += sum(
                    1 for f in fnames
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
                )
        else:
            # Try to find nested folder
            for dirpath, dirnames, _ in os.walk(CASIA_EXTRACT_DIR):
                if cls in dirnames:
                    nested = os.path.join(dirpath, cls)
                    for dp, _, fnames in os.walk(nested):
                        n += sum(
                            1 for f in fnames
                            if f.lower().endswith(
                                (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
                            )
                        )
                    break
        casia_counts[cls] = n

    print("  CASIA v2.0 file counts:")
    for cls, n in casia_counts.items():
        label = "Authentic" if cls == "Au" else "Tampered"
        print(f"    {cls} ({label:>10s}) : {n:,} images")

    total_casia = sum(casia_counts.values())
    print(f"    {'TOTAL':>18s} : {total_casia:,} images")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n  " + "-" * 56)
    print(f"  Combined dataset size : {total_cifake + total_casia:,} images")
    print("  " + "-" * 56)

    if total_cifake == 0:
        print("  WARNING: CIFAKE download may have failed. Check ~/.kaggle/kaggle.json")
    if total_casia == 0:
        print("  WARNING: CASIA extraction may have failed. Check Drive zip path.")

    return {
        "cifake_counts": cifake_counts,
        "casia_counts":  casia_counts,
        "total":         total_cifake + total_casia,
    }


# =============================================================================
# SECTION 10: main()
# =============================================================================

def main():
    """
    Full DeepProvenance Module 1 training pipeline:

      1. GPU check
      2. Dataset download & verification
      3. Build DataLoaders (CIFAKE + CASIA combined)
      4. Train Dual-Stream CNN+FFT model (30 epochs, AMP, early stopping)
      5. Evaluate on held-out test set  (accuracy, F1, ROC-AUC, confusion matrix)
      6. Print final summary with checkpoint paths

    Run on Colab with:
        !python colab_train_module1.py
    """
    t_start = time.time()

    # ── 1. GPU ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DeepProvenance — Module 1 Training")
    print("  Dual-Stream CNN + FFT Classifier")
    print("=" * 60)
    device = check_gpu()

    # ── 2. Create output directories ──────────────────────────────────────
    for d in [LOCAL_CKPT_DIR, DATA_DIR, CIFAKE_DIR, CASIA_EXTRACT_DIR]:
        os.makedirs(d, exist_ok=True)

    if os.path.isdir('/content/drive'):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print(f"  Drive mounted  : {DRIVE_PATH}")
    else:
        print("  Drive NOT mounted — checkpoints will be saved locally only.")
        print("  To mount: from google.colab import drive; drive.mount('/content/drive')")

    # ── 3. Download datasets ──────────────────────────────────────────────
    ds_info = download_datasets()

    # ── 4. Build DataLoaders ──────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=2,
    )

    # ── 5. Build model ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Building Model")
    print("=" * 60)
    model = DualStreamClassifier(num_classes=NUM_CLASSES, pretrained=True)
    params = model.count_parameters()
    print(f"  Architecture  : EfficientNet-B4 + FFT-CNN + Attention Fusion")
    print(f"  Total params  : {params['total']:,}")
    print(f"  Trainable     : {params['trainable']:,}")

    # ── 6. Train ──────────────────────────────────────────────────────────
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=NUM_EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        warmup_epochs=3,
        local_ckpt=BEST_CKPT_LOCAL,
        drive_ckpt=BEST_CKPT_DRIVE,
    )

    # ── 7. Evaluate ───────────────────────────────────────────────────────
    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        checkpoint_path=BEST_CKPT_LOCAL,
        confusion_local=CONFUSION_PNG,
        confusion_drive=CONFUSION_DRIVE_PNG,
    )

    # ── 8. Final summary ──────────────────────────────────────────────────
    t_elapsed = time.time() - t_start
    hours, rem = divmod(int(t_elapsed), 3600)
    mins, secs  = divmod(rem, 60)

    best_epoch  = history["best_epoch"]
    best_val    = max(history["val_acc"]) if history["val_acc"] else float("nan")

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY — DeepProvenance Module 1")
    print("=" * 60)
    print(f"  Total training time : {hours:02d}h {mins:02d}m {secs:02d}s")
    print(f"  Best val accuracy   : {best_val:.2f}%  (epoch {best_epoch}/{NUM_EPOCHS})")
    print(f"  Test accuracy       : {metrics['accuracy'] * 100:.2f}%")
    print(f"  Test F1 (macro)     : {metrics['f1_macro']:.4f}")
    print(f"  Test ROC-AUC        : {metrics['roc_auc']:.4f}")
    print()
    print(f"  Checkpoint (local)  : {BEST_CKPT_LOCAL}")
    if os.path.isdir('/content/drive'):
        print(f"  Checkpoint (Drive)  : {BEST_CKPT_DRIVE}")
        print(f"  Confusion matrix    : {CONFUSION_DRIVE_PNG}")
    print()
    print("  ─────────────────────────────────────────────────────")
    print("  Next step:")
    print("  Download dual_stream_best.pth to your local")
    print("  DeepProvenance/checkpoints/ folder")
    print("  ─────────────────────────────────────────────────────")

    # Save history JSON for plotting later
    history_path = f'{LOCAL_CKPT_DIR}/module1_history.json'
    with open(history_path, "w") as f:
        json.dump({"history": history, "metrics": metrics}, f, indent=2)
    print(f"  History JSON        : {history_path}")
    if os.path.isdir('/content/drive'):
        shutil.copy2(history_path, f'{CHECKPOINT_DIR}/module1_history.json')

    print("=" * 60)
    print("  Module 1 complete.")
    print("=" * 60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
