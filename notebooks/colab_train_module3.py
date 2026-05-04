# =============================================================================
# DeepProvenance - Module 3: Contrastive Fingerprint Attribution (SimCLR)
# Colab Training Script (run with: !python colab_train_module3.py)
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
import json
import random
import math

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
    import kaggle  # noqa: F401
except ImportError:
    pip_install("kaggle")

try:
    from datasets import load_dataset
except ImportError:
    pip_install("datasets")
    from datasets import load_dataset

try:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score
except ImportError:
    pip_install("scikit-learn")
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score

try:
    from PIL import Image
except ImportError:
    pip_install("Pillow")
    from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset
from torchvision import transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths — mirrors Module 1/2 layout
# ---------------------------------------------------------------------------
DRIVE_PATH      = '/content/drive/MyDrive/DeepProvenance'
CHECKPOINT_DIR  = f'{DRIVE_PATH}/checkpoints'
DATA_DIR        = '/content/data'
PROJECT_DIR     = '/content/DeepProvenance'

FACES_DIR       = f'{DATA_DIR}/140k_faces'
DIFFUSION_DIR   = f'{DATA_DIR}/diffusiondb'

LOCAL_CKPT_DIR  = f'{PROJECT_DIR}/checkpoints'
BEST_CKPT_LOCAL = f'{LOCAL_CKPT_DIR}/fingerprint_encoder_best.pth'
BEST_CKPT_DRIVE = f'{CHECKPOINT_DIR}/fingerprint_encoder_best.pth'
TSNE_LOCAL      = f'{LOCAL_CKPT_DIR}/module3_tsne.png'
TSNE_DRIVE      = f'{CHECKPOINT_DIR}/module3_tsne.png'

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_EPOCHS    = 50
BATCH_SIZE    = 64
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
PATIENCE      = 7
TEMPERATURE   = 0.07
EMBED_DIM     = 128
IMAGE_SIZE    = 224
KNN_K         = 5
SEED          = 42

# Generator class labels (for k-NN evaluation)
GENERATOR_CLASSES = ["real_face", "fake_face", "diffusion"]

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
    mem  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"  GPU    : {name}")
    print(f"  VRAM   : {mem:.1f} GB")
    print(f"  CUDA   : {torch.version.cuda}")
    print(f"  PyTorch: {torch.__version__}")
    return torch.device("cuda")


# =============================================================================
# SECTION 3: MODEL — FINGERPRINT ENCODER (SimCLR)
# =============================================================================
# Architecture:
#   Backbone  : ResNet-50 (pretrained ImageNet) — fc layer removed
#   Projector : 2-layer MLP  (2048 → 512 → 128, BN + ReLU between)
#   Output    : L2-normalised 128-dim embedding on unit hypersphere
#
# During training  → contrastive pairs through projector
# During inference → backbone features (2048-dim) used for k-NN attribution
# =============================================================================

class ProjectionHead(nn.Module):
    """
    SimCLR 2-layer MLP projection head.
    Maps backbone features to L2-normalised contrastive embedding space.
    """
    def __init__(self, in_dim: int = 2048, hidden_dim: int = 512, out_dim: int = EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class FingerprintEncoder(nn.Module):
    """
    ResNet-50 backbone + projection head for GAN/Diffusion fingerprint learning.

    forward() returns a dict:
        feat       — (B, 2048) backbone features  [use for k-NN]
        projection — (B, 128)  L2-normalised embedding  [use for NT-Xent]
    """

    def __init__(self, embed_dim: int = EMBED_DIM, pretrained: bool = True):
        super().__init__()

        weights   = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone  = tvm.resnet50(weights=weights)
        # Strip the final FC — keep everything up to and including avgpool
        self.encoder   = nn.Sequential(*list(backbone.children())[:-1])
        self.projector = ProjectionHead(in_dim=2048, hidden_dim=512, out_dim=embed_dim)
        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 2048-dim backbone feature."""
        feat = self.encoder(x)                   # (B, 2048, 1, 1)
        return feat.view(feat.size(0), -1)       # (B, 2048)

    def forward(self, x: torch.Tensor) -> dict:
        feat = self.encode(x)
        proj = self.projector(feat)
        return {"feat": feat, "projection": proj}

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# =============================================================================
# SECTION 4: NT-XENT LOSS
# =============================================================================
# Normalized Temperature-scaled Cross Entropy (Chen et al., SimCLR 2020).
#
# For a batch of N image pairs:
#   z_i, z_j ∈ R^128  (L2 normalised) — positive pairs
#   All other 2(N-1) embeddings are negatives.
# Loss = mean cross-entropy over 2N samples with positives as targets.
# =============================================================================

class NTXentLoss(nn.Module):
    """
    SimCLR NT-Xent contrastive loss.

    Args:
        temperature — softmax temperature τ (default 0.07)
    """

    def __init__(self, temperature: float = TEMPERATURE):
        super().__init__()
        self.temperature = temperature
        self.criterion   = nn.CrossEntropyLoss()

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_i, z_j — (N, D) L2-normalised embeddings of two augmented views
        Returns:
            scalar contrastive loss
        """
        N = z_i.size(0)
        z = torch.cat([z_i, z_j], dim=0)          # (2N, D)

        # Pairwise cosine similarity (already L2-normalised → dot product)
        sim = torch.mm(z, z.T) / self.temperature  # (2N, 2N)

        # Mask out self-comparisons
        mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
        sim.masked_fill_(mask, -1e9)

        # Positive pair indices
        labels = torch.cat([
            torch.arange(N, 2 * N, device=z.device),
            torch.arange(0, N,      device=z.device),
        ])

        return self.criterion(sim, labels)


# =============================================================================
# SECTION 5: AUGMENTATION PIPELINE
# =============================================================================
# SimCLR augmentation: two random views of the same image form a positive pair.
# The augmentations are strong to force the encoder to learn invariant features.
# =============================================================================

def _simclr_aug(size: int = IMAGE_SIZE) -> transforms.Compose:
    """Strong SimCLR augmentation for contrastive view generation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.8, contrast=0.8,
                                   saturation=0.8, hue=0.2)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=int(0.1 * size) | 1,
                                    sigma=(0.1, 2.0))
        ], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _eval_transform(size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic transform for k-NN evaluation (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# =============================================================================
# SECTION 6: DATASETS
# =============================================================================

# ---------------------------------------------------------------------------
# 6a. ContrastiveWrapper
# Wraps any Dataset that returns (image_tensor, label).
# For contrastive training: applies SimCLR augmentation TWICE per image,
# returning two different random views (xi, xj) as a positive pair.
# ---------------------------------------------------------------------------

class ContrastiveWrapper(Dataset):
    """
    Wraps a base Dataset to produce SimCLR positive pairs.

    __getitem__ returns:
        (view_i, view_j, label)
        where view_i and view_j are two random augmentations of the same image.
    """
    def __init__(self, base_dataset: Dataset, aug: transforms.Compose):
        self.base = base_dataset
        self.aug  = aug

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        item = self.base[idx]
        # base dataset may return (tensor, label) or (pil, label)
        img_raw, label = item[0], item[1]

        # Convert tensor back to PIL for augmentation if needed
        if isinstance(img_raw, torch.Tensor):
            # denormalise or treat as raw float
            arr = (img_raw.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(arr).convert("RGB")
        else:
            pil = img_raw.convert("RGB")

        return self.aug(pil), self.aug(pil), label


# ---------------------------------------------------------------------------
# 6b. 140k Real and Fake Faces Dataset
# Kaggle: xhlulu/140k-real-and-fake-faces
# Expected layout after unzip:
#   /content/data/140k_faces/
#       real_vs_fake/
#           train/real/  *.jpg
#           train/fake/  *.jpg
#           valid/real/
#           valid/fake/
# Labels: real_face → 0, fake_face → 1
# ---------------------------------------------------------------------------

VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")


class FacesDataset(Dataset):
    """
    Dataset for 140k Real and Fake Faces.
    Scans all images under `root_dir`/real/ and `root_dir`/fake/.

    Returns: (PIL Image, label_str)
    """
    CLASS_TO_IDX = {"real": 0, "fake": 1}
    CLASS_TO_NAME = {"real": "real_face", "fake": "fake_face"}

    def __init__(self, root_dir: str, transform=None):
        self.transform = transform
        self.samples   = []

        for cls_name, cls_idx in self.CLASS_TO_IDX.items():
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                print(f"  [FacesDataset] WARNING: {cls_dir} not found")
                continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(VALID_EXTS):
                    self.samples.append((
                        os.path.join(cls_dir, f),
                        cls_idx,
                        self.CLASS_TO_NAME[cls_name],
                    ))

        print(f"  [FacesDataset] root={root_dir} | "
              f"real={sum(1 for _,l,_ in self.samples if l==0)} | "
              f"fake={sum(1 for _,l,_ in self.samples if l==1)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, class_name = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.fromarray(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

        if self.transform:
            img = self.transform(img)
        return img, label


# ---------------------------------------------------------------------------
# 6c. DiffusionDB Dataset (HuggingFace)
# poloclub/diffusiondb  split: 2m_first_1k (1000 AI-generated images)
# Label: diffusion → 2
# Images are PIL objects in the HF dataset's "image" column.
# ---------------------------------------------------------------------------

class DiffusionDBDataset(Dataset):
    """
    Wraps the HuggingFace DiffusionDB dataset (2m_first_1k split).
    Returns: (PIL Image, label=2, class_name='diffusion')
    """

    def __init__(self, hf_dataset, transform=None):
        self.data      = hf_dataset
        self.transform = transform
        print(f"  [DiffusionDB] {len(self.data)} samples loaded")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        try:
            img = item["image"].convert("RGB")
        except Exception:
            img = Image.fromarray(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

        if self.transform:
            img = self.transform(img)
        return img, 2   # label 2 = diffusion


# =============================================================================
# SECTION 7: DATA LOADING — get_contrastive_loaders() + get_eval_loaders()
# =============================================================================

def _download_faces_if_needed():
    """Download 140k Real and Fake Faces from Kaggle if not present."""
    check_dir = os.path.join(FACES_DIR, "real_vs_fake", "train", "real")
    if os.path.isdir(check_dir) and len(os.listdir(check_dir)) > 0:
        print(f"  [Faces] Already present at {FACES_DIR}")
        return

    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.isfile(kaggle_json):
        raise FileNotFoundError(
            "~/.kaggle/kaggle.json not found.\n"
            "Upload your Kaggle token to Colab:\n"
            "  !mkdir -p ~/.kaggle && cp /content/drive/MyDrive/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
        )

    os.makedirs(FACES_DIR, exist_ok=True)
    print("  [Faces] Downloading from Kaggle ...")
    subprocess.check_call([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "xhlulu/140k-real-and-fake-faces",
        "--unzip", "-p", FACES_DIR,
    ])
    print("  [Faces] Download complete.")


def _load_diffusiondb():
    """Load DiffusionDB 2m_first_1k split from HuggingFace."""
    os.makedirs(DIFFUSION_DIR, exist_ok=True)
    print("  [DiffusionDB] Loading from HuggingFace (2m_first_1k) ...")
    hf_ds = load_dataset(
        "poloclub/diffusiondb",
        "2m_first_1k",
        split="train",
        cache_dir=DIFFUSION_DIR,
        trust_remote_code=True,
    )
    print(f"  [DiffusionDB] Loaded {len(hf_ds)} samples.")
    return hf_ds


def get_contrastive_loaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = 2,
    val_split: float = 0.10,
    seed: int = SEED,
):
    """
    Build train/val DataLoaders for SimCLR contrastive training.
    Each batch returns (view_i, view_j, labels) tensors.

    Sources:
        - 140k Faces: train/real + train/fake (up to 60k per class, capped for memory)
        - DiffusionDB: 1k AI-generated images

    Returns: train_loader, val_loader
    """
    print("\n" + "=" * 60)
    print("  Building Contrastive DataLoaders")
    print("=" * 60)

    _download_faces_if_needed()
    hf_ds = _load_diffusiondb()

    aug = _simclr_aug()

    # Faces train split
    faces_train_dir = os.path.join(FACES_DIR, "real_vs_fake", "train")
    faces_ds        = FacesDataset(faces_train_dir, transform=None)
    faces_contrast  = ContrastiveWrapper(faces_ds, aug=aug)

    # DiffusionDB
    diff_ds       = DiffusionDBDataset(hf_ds, transform=None)
    diff_contrast = ContrastiveWrapper(diff_ds, aug=aug)

    combined = ConcatDataset([faces_contrast, diff_contrast])

    n       = len(combined)
    n_val   = int(n * val_split)
    n_train = n - n_val

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(combined, [n_train, n_val], generator=gen)

    print(f"  Contrastive Train: {len(train_ds):,}  Val: {len(val_ds):,}")

    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=True, drop_last=True)
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    return train_loader, val_loader


def get_eval_loaders(
    batch_size: int = 128,
    num_workers: int = 2,
    eval_split: float = 0.20,
    seed: int = SEED,
):
    """
    Build support-set and query-set DataLoaders for k-NN evaluation.
    Uses a deterministic transform (no augmentation).

    Returns: support_loader, query_loader
             Each yields (image_tensor, label) batches.
    """
    tf = _eval_transform()

    faces_valid_dir = os.path.join(FACES_DIR, "real_vs_fake", "valid")
    faces_eval      = FacesDataset(faces_valid_dir, transform=tf)

    hf_ds   = _load_diffusiondb()
    diff_eval = DiffusionDBDataset(hf_ds, transform=tf)

    combined = ConcatDataset([faces_eval, diff_eval])
    n        = len(combined)
    n_query  = int(n * eval_split)
    n_supp   = n - n_query

    gen = torch.Generator().manual_seed(seed)
    supp_ds, query_ds = random_split(combined, [n_supp, n_query], generator=gen)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    supp_loader  = DataLoader(supp_ds,  shuffle=True,  **kw)
    query_loader = DataLoader(query_ds, shuffle=False, **kw)

    print(f"  k-NN Support: {len(supp_ds):,}  Query: {len(query_ds):,}")
    return supp_loader, query_loader


# =============================================================================
# SECTION 8: CHECKPOINT HELPERS
# =============================================================================

def _save_checkpoint(state: dict, local_path: str, drive_path: str) -> bool:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    torch.save(state, local_path)
    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(drive_path), exist_ok=True)
        shutil.copy2(local_path, drive_path)
        return True
    return False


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
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    local_ckpt: str = BEST_CKPT_LOCAL,
    drive_ckpt: str = BEST_CKPT_DRIVE,
) -> dict:
    """
    SimCLR contrastive training with:
      - NT-Xent loss (temperature=0.07)
      - AdamW optimizer + cosine annealing LR
      - Mixed precision (GradScaler)
      - Gradient clipping (max_norm=1.0)
      - Early stopping on val loss (patience=7)
      - Dual checkpoint save (local + Drive)

    Each batch from the loader yields: (view_i, view_j, labels)
    Only view_i and view_j are used for contrastive loss.

    Prints:
        Epoch X/50 | Train Loss: X.XXXX | Val Loss: X.XXXX | Saved: YES/NO
    """
    model.to(device)
    criterion = NTXentLoss(temperature=TEMPERATURE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )
    scaler = GradScaler()

    history = {"train_loss": [], "val_loss": [], "best_epoch": 0}
    best_val_loss    = float("inf")
    epochs_no_improv = 0

    print("\n" + "=" * 60)
    print("  SimCLR Contrastive Training — Module 3")
    print(f"  Epochs: {num_epochs}  |  LR: {lr}  |  Temp: {TEMPERATURE}  |  Patience: {patience}")
    print("=" * 60)

    for epoch in range(1, num_epochs + 1):

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        n_batches    = 0

        bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{num_epochs} [Train]",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in bar:
            view_i, view_j, _ = batch
            view_i = view_i.to(device, non_blocking=True)
            view_j = view_j.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                z_i = model(view_i)["projection"]
                z_j = model(view_j)["projection"]
                loss = criterion(z_i, z_j)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            n_batches    += 1
            bar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        avg_train_loss = running_loss / max(n_batches, 1)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss  = 0.0
        n_val_bat = 0

        with torch.no_grad():
            for batch in tqdm(
                val_loader,
                desc=f"Epoch {epoch:02d}/{num_epochs} [Val]  ",
                leave=False,
                dynamic_ncols=True,
            ):
                view_i, view_j, _ = batch
                view_i = view_i.to(device, non_blocking=True)
                view_j = view_j.to(device, non_blocking=True)

                with autocast():
                    z_i = model(view_i)["projection"]
                    z_j = model(view_j)["projection"]
                    loss = criterion(z_i, z_j)

                val_loss  += loss.item()
                n_val_bat += 1

        avg_val_loss = val_loss / max(n_val_bat, 1)
        current_lr   = optimizer.param_groups[0]["lr"]

        # ── Checkpoint ────────────────────────────────────────────────────
        saved = False
        if avg_val_loss < best_val_loss:
            best_val_loss    = avg_val_loss
            epochs_no_improv = 0
            history["best_epoch"] = epoch
            state = {
                "epoch":               epoch,
                "model_state_dict":    model.state_dict(),
                "optimizer_state_dict":optimizer.state_dict(),
                "val_loss":            avg_val_loss,
                "train_loss":          avg_train_loss,
            }
            _save_checkpoint(state, local_ckpt, drive_ckpt)
            saved = True
        else:
            epochs_no_improv += 1

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Saved: {'YES' if saved else 'NO '} | "
            f"Best: {best_val_loss:.4f}"
        )

        if epochs_no_improv >= patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs).")
            break

    print("\n" + "=" * 60)
    print(f"  Training complete.  Best Val Loss: {best_val_loss:.4f} "
          f"(epoch {history['best_epoch']})")
    print("=" * 60)
    return history


# =============================================================================
# SECTION 10: EMBEDDING EXTRACTION
# =============================================================================

@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple:
    """
    Run model in eval mode and collect backbone embeddings + labels.

    Returns:
        embeddings — (N, 2048) numpy array
        labels     — (N,)      numpy int array
    """
    model.eval()
    all_embeds = []
    all_labels = []

    for batch in tqdm(loader, desc="  Extracting embeddings", dynamic_ncols=True):
        # Loader may yield (img, label) or (vi, vj, label)
        if len(batch) == 3:
            imgs = batch[0]
        else:
            imgs = batch[0]
        labels = batch[-1]

        imgs = imgs.to(device, non_blocking=True)
        with autocast():
            feats = model.encode(imgs)   # (B, 2048)

        all_embeds.append(feats.cpu().numpy())
        all_labels.extend(labels.numpy().tolist() if hasattr(labels, 'numpy') else labels.tolist())

    return np.concatenate(all_embeds, axis=0), np.array(all_labels, dtype=np.int64)


# =============================================================================
# SECTION 11: K-NN EVALUATION
# =============================================================================

def evaluate_knn(
    model: nn.Module,
    support_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    k: int = KNN_K,
    checkpoint_path: str = BEST_CKPT_LOCAL,
) -> dict:
    """
    Load best checkpoint, build k-NN on support embeddings,
    evaluate on query embeddings.

    Returns:
        metrics dict: {knn_accuracy, k}
    """
    print("\n" + "=" * 60)
    print("  k-NN Attribution Evaluation — Module 3")
    print("=" * 60)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train_model() first."
        )

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print(f"  Loaded: epoch={state.get('epoch','?')}  "
          f"val_loss={state.get('val_loss', float('nan')):.4f}")
    model.to(device)

    print("  Building support set embeddings ...")
    support_embeds, support_labels = extract_embeddings(model, support_loader, device)

    print("  Building query set embeddings ...")
    query_embeds, query_labels = extract_embeddings(model, query_loader, device)

    # Fit k-NN on support embeddings
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(support_embeds, support_labels)

    # Predict on query
    query_preds = knn.predict(query_embeds)
    knn_acc     = accuracy_score(query_labels, query_preds)

    print(f"\n  k-NN Accuracy (k={k}) : {knn_acc * 100:.2f}%")

    # Per-class breakdown
    label_names = {0: "real_face", 1: "fake_face", 2: "diffusion"}
    for cls_idx, cls_name in label_names.items():
        mask  = query_labels == cls_idx
        if mask.sum() == 0:
            continue
        cls_acc = accuracy_score(query_labels[mask], query_preds[mask])
        print(f"    [{cls_name:>12s}]  {cls_acc * 100:.2f}%  "
              f"(n={int(mask.sum())})")

    return {
        "knn_accuracy":    float(knn_acc),
        "k":               k,
        "support_embeds":  support_embeds,
        "support_labels":  support_labels,
        "query_embeds":    query_embeds,
        "query_labels":    query_labels,
    }


# =============================================================================
# SECTION 12: T-SNE VISUALIZATION
# =============================================================================

def save_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    local_path: str = TSNE_LOCAL,
    drive_path: str = TSNE_DRIVE,
    max_samples: int = 3000,
    perplexity: int = 40,
    seed: int = SEED,
):
    """
    Compute t-SNE on `embeddings` and save a scatter-plot PNG.
    Subsamples to `max_samples` for speed on Colab.

    Colors:
        0 = real_face   (blue)
        1 = fake_face   (red)
        2 = diffusion   (green)
    """
    print("\n  Computing t-SNE ...")

    # Subsample if needed
    n = len(embeddings)
    if n > max_samples:
        rng   = np.random.RandomState(seed)
        idxs  = rng.choice(n, max_samples, replace=False)
        embeddings = embeddings[idxs]
        labels     = labels[idxs]

    tsne    = TSNE(n_components=2, perplexity=perplexity,
                   random_state=seed, n_iter=1000, verbose=0)
    coords  = tsne.fit_transform(embeddings)   # (N, 2)

    palette    = {0: "#4C9BE8", 1: "#E84C4C", 2: "#4CE87A"}
    label_name = {0: "Real Face", 1: "Fake Face (GAN)", 2: "AI Diffusion"}
    markers    = {0: "o", 1: "s", 2: "^"}

    fig, ax = plt.subplots(figsize=(10, 8))
    for cls_idx in sorted(np.unique(labels)):
        mask = labels == cls_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=palette[cls_idx],
            marker=markers[cls_idx],
            label=label_name[cls_idx],
            alpha=0.6,
            s=20,
            edgecolors="none",
        )

    ax.set_title(
        "DeepProvenance — Module 3: Fingerprint Embedding Space (t-SNE)",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.set_xlabel("t-SNE Dim 1", fontsize=10)
    ax.set_ylabel("t-SNE Dim 2", fontsize=10)
    ax.legend(fontsize=10, markerscale=2.0, loc="best")
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    fig.savefig(local_path, dpi=150, bbox_inches="tight")
    print(f"  t-SNE saved : {local_path}")
    plt.close(fig)

    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(drive_path), exist_ok=True)
        shutil.copy2(local_path, drive_path)
        print(f"  Drive copy  : {drive_path}")


# =============================================================================
# SECTION 13: main()
# =============================================================================

def main():
    """
    Full Module 3 pipeline:
      1.  GPU check
      2.  Download 140k Faces (Kaggle) + load DiffusionDB (HuggingFace)
      3.  Build contrastive DataLoaders
      4.  Build FingerprintEncoder (ResNet50 + MLP head)
      5.  Train with SimCLR NT-Xent loss (50 epochs, AMP, early stopping)
      6.  Build eval DataLoaders (support + query)
      7.  k-NN attribution evaluation
      8.  t-SNE visualization → saved locally and to Drive
      9.  Print final summary

    Run with: !python colab_train_module3.py
    """
    t_start = time.time()

    print("\n" + "=" * 60)
    print("  DeepProvenance — Module 3")
    print("  Contrastive Fingerprint Attribution (SimCLR)")
    print("=" * 60)

    # 1. GPU
    device = check_gpu()

    # 2. Directories
    for d in [LOCAL_CKPT_DIR, DATA_DIR, FACES_DIR, DIFFUSION_DIR]:
        os.makedirs(d, exist_ok=True)

    if os.path.isdir('/content/drive'):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print(f"  Drive mounted : {DRIVE_PATH}")
    else:
        print("  Drive NOT mounted — local save only.")
        print("  Mount: from google.colab import drive; drive.mount('/content/drive')")

    # 3. Contrastive loaders
    train_loader, val_loader = get_contrastive_loaders(
        batch_size=BATCH_SIZE, num_workers=2
    )

    # 4. Model
    print("\n" + "=" * 60)
    print("  Building Model")
    print("=" * 60)
    model  = FingerprintEncoder(embed_dim=EMBED_DIM, pretrained=True)
    params = model.count_parameters()
    print(f"  Architecture : ResNet50 + 2-layer MLP (→ {EMBED_DIM}-dim L2 embed)")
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
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        local_ckpt=BEST_CKPT_LOCAL,
        drive_ckpt=BEST_CKPT_DRIVE,
    )

    # 6. Eval loaders
    support_loader, query_loader = get_eval_loaders(
        batch_size=128, num_workers=2
    )

    # 7. k-NN evaluation
    eval_results = evaluate_knn(
        model=model,
        support_loader=support_loader,
        query_loader=query_loader,
        device=device,
        k=KNN_K,
        checkpoint_path=BEST_CKPT_LOCAL,
    )

    # 8. t-SNE — combine support + query for a richer visualization
    all_embeds = np.concatenate([
        eval_results["support_embeds"],
        eval_results["query_embeds"],
    ], axis=0)
    all_labels = np.concatenate([
        eval_results["support_labels"],
        eval_results["query_labels"],
    ], axis=0)

    save_tsne(
        embeddings=all_embeds,
        labels=all_labels,
        local_path=TSNE_LOCAL,
        drive_path=TSNE_DRIVE,
        max_samples=3000,
    )

    # 9. Save history JSON
    history_path = f'{LOCAL_CKPT_DIR}/module3_history.json'
    with open(history_path, "w") as f:
        json.dump({
            "history": {k: v for k, v in history.items() if k != "best_epoch"},
            "best_epoch": history["best_epoch"],
            "knn_accuracy": eval_results["knn_accuracy"],
            "k": eval_results["k"],
        }, f, indent=2)
    if os.path.isdir('/content/drive'):
        shutil.copy2(history_path, f'{CHECKPOINT_DIR}/module3_history.json')

    # 10. Final summary
    t_elapsed = time.time() - t_start
    h, rem    = divmod(int(t_elapsed), 3600)
    m, s      = divmod(rem, 60)
    best_loss = min(history["val_loss"]) if history["val_loss"] else float("nan")

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY — DeepProvenance Module 3")
    print("=" * 60)
    print(f"  Total time          : {h:02d}h {m:02d}m {s:02d}s")
    print(f"  Best Val Loss       : {best_loss:.4f}  (epoch {history['best_epoch']}/{NUM_EPOCHS})")
    print(f"  k-NN Accuracy (k={KNN_K}): {eval_results['knn_accuracy'] * 100:.2f}%")
    print()
    print(f"  Checkpoint (local)  : {BEST_CKPT_LOCAL}")
    if os.path.isdir('/content/drive'):
        print(f"  Checkpoint (Drive)  : {BEST_CKPT_DRIVE}")
        print(f"  t-SNE plot          : {TSNE_DRIVE}")
        print(f"  History JSON        : {CHECKPOINT_DIR}/module3_history.json")
    print()
    print("  ─────────────────────────────────────────────────────")
    print("  Next step:")
    print("  Download fingerprint_encoder_best.pth to your local")
    print("  DeepProvenance/checkpoints/ folder")
    print("  ─────────────────────────────────────────────────────")
    print("=" * 60)
    print("  Module 3 complete.")
    print("=" * 60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
