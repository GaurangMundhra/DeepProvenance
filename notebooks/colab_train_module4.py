# =============================================================================
# DeepProvenance - Module 4: Temporal LSTM Video Deepfake Detector
# Colab Training Script (run with: !python colab_train_module4.py)
# GPU: Google Colab T4  |  Framework: PyTorch + Mixed Precision
#
# Pipeline:
#   FaceForensics++ video → extract frames at 1fps (OpenCV)
#   → score each frame with Module 1 DualStreamClassifier checkpoint
#   → compute Farneback optical flow magnitude between consecutive frames
#   → sequence of [frame_score, flow_magnitude] → BiLSTM → REAL/FAKE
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
import glob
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
    import cv2
except ImportError:
    pip_install("opencv-python-headless")
    import cv2

try:
    import timm
except ImportError:
    pip_install("timm")
    import timm

try:
    from sklearn.metrics import accuracy_score, f1_score
except ImportError:
    pip_install("scikit-learn")
    from sklearn.metrics import accuracy_score, f1_score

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

# ---------------------------------------------------------------------------
# Paths — mirrors Module 1/2/3 layout
# ---------------------------------------------------------------------------
DRIVE_PATH      = '/content/drive/MyDrive/DeepProvenance'
CHECKPOINT_DIR  = f'{DRIVE_PATH}/checkpoints'
DATA_DIR        = '/content/data'
PROJECT_DIR     = '/content/DeepProvenance'

FF_DRIVE_DIR    = f'{DRIVE_PATH}/ff++'          # user uploads FF++ here
FF_LOCAL_DIR    = f'{DATA_DIR}/ff++'            # extracted locally
FRAMES_DIR      = f'{DATA_DIR}/ff_frames'       # extracted frame cache

# Module 1 checkpoint (must exist from colab_train_module1.py run)
MODULE1_CKPT    = f'{CHECKPOINT_DIR}/module1_best.pth'
MODULE1_LOCAL   = f'{PROJECT_DIR}/checkpoints/module1_best.pth'

LOCAL_CKPT_DIR  = f'{PROJECT_DIR}/checkpoints'
BEST_CKPT_LOCAL = f'{LOCAL_CKPT_DIR}/temporal_lstm_best.pth'
BEST_CKPT_DRIVE = f'{CHECKPOINT_DIR}/temporal_lstm_best.pth'
TIMELINE_LOCAL  = f'{LOCAL_CKPT_DIR}/module4_timeline.png'
TIMELINE_DRIVE  = f'{CHECKPOINT_DIR}/module4_timeline.png'

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_EPOCHS    = 20
BATCH_SIZE    = 16
LR            = 1e-3
PATIENCE      = 5
IMAGE_SIZE    = 224
FPS_EXTRACT   = 1          # frames per second to sample from video
MAX_SEQ_LEN   = 30         # max frames per video sequence
LSTM_HIDDEN   = 128
LSTM_LAYERS   = 2
LSTM_DROPOUT  = 0.3
SEED          = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

FRAME_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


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
# SECTION 3: MODULE 1 DUAL-STREAM MODEL (inline, for frame scoring)
# =============================================================================
# Defined inline so this script is fully self-contained.
# Weights loaded from MODULE1_CKPT saved on Drive.
# =============================================================================

class FFTMagnitude(nn.Module):
    def forward(self, x):
        gray = 0.2989*x[:,0:1] + 0.5870*x[:,1:2] + 0.1140*x[:,2:3]
        f    = torch.fft.fft2(gray)
        f    = torch.fft.fftshift(f, dim=(-2, -1))
        mag  = torch.log1p(torch.abs(f))
        b    = mag.size(0)
        mn   = mag.view(b,-1).min(1).values.view(b,1,1,1)
        mx   = mag.view(b,-1).max(1).values.view(b,1,1,1)
        mag  = (mag - mn) / (mx - mn + 1e-8)
        return mag.expand(-1, 3, -1, -1)


class FFTStream(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.fft = FFTMagnitude()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32,  7, 2, 3, bias=False), nn.BatchNorm2d(32),  nn.ReLU(True),
            nn.Conv2d(32, 64, 5, 2, 2, bias=False), nn.BatchNorm2d(64),  nn.ReLU(True),
            nn.Conv2d(64,128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, out_dim, 3, 2, 1, bias=False), nn.BatchNorm2d(out_dim), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(self.fft(x)).view(x.size(0), -1)


class AttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, hidden=512, out_dim=512):
        super().__init__()
        self.proj_a  = nn.Linear(dim_a, hidden, bias=False)
        self.proj_b  = nn.Linear(dim_b, hidden, bias=False)
        self.gate    = nn.Sequential(nn.Linear(hidden*2,128), nn.ReLU(True),
                                     nn.Linear(128,1), nn.Sigmoid())
        self.out_proj= nn.Sequential(nn.Linear(hidden, out_dim), nn.ReLU(True))

    def forward(self, fa, fb):
        pa    = self.proj_a(fa)
        pb    = self.proj_b(fb)
        alpha = self.gate(torch.cat([pa, pb], dim=1))
        fused = alpha * pa + (1.0 - alpha) * pb
        return self.out_proj(fused), alpha.squeeze(1)


class DualStreamClassifier(nn.Module):
    """Module 1 model — inline copy for frame scoring in Module 4."""
    EFFICIENT_DIM = 1792

    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.efficientnet = timm.create_model(
            'efficientnet_b4', pretrained=pretrained,
            num_classes=0, global_pool='avg'
        )
        self.fft_stream = FFTStream(out_dim=256)
        self.fusion     = AttentionFusion(self.EFFICIENT_DIM, 256, 512, 512)
        self.head       = nn.Sequential(nn.Dropout(0.4), nn.Linear(512, num_classes))

    def forward(self, x):
        fa     = self.efficientnet(x)
        fb     = self.fft_stream(x)
        fused, alpha = self.fusion(fa, fb)
        return {"logits": self.head(fused), "alpha": alpha}


# =============================================================================
# SECTION 4: TEMPORAL LSTM MODEL
# =============================================================================
# Input  : (B, T, 2) — T timesteps, 2 features: [frame_score, flow_magnitude]
# Output : (B, 1) raw logit → sigmoid → P(FAKE)
# =============================================================================

class TemporalLSTM(nn.Module):
    """
    Bidirectional LSTM for temporal deepfake detection.

    Input features per timestep:
        [0] frame_score    — P(fake) from Module 1 DualStreamClassifier (float 0-1)
        [1] flow_magnitude — mean Farneback optical flow magnitude (float, normalised)

    Architecture:
        BiLSTM (hidden=128, layers=2, dropout=0.3)
        → mean-pool over time (handles variable-length sequences)
        → FC(256 → 64) → ReLU → Dropout(0.3)
        → FC(64 → 1) → sigmoid at inference
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = LSTM_HIDDEN,
        num_layers: int = LSTM_LAYERS,
        dropout: float = LSTM_DROPOUT,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2   # bidirectional doubles the output dim

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x       — (B, T, 2) float tensor
            lengths — (B,) actual sequence lengths for mean-pooling (optional)
        Returns:
            logits — (B, 1) raw logit
        """
        out, _ = self.lstm(x)   # (B, T, 2*H)

        # Mean-pool over the valid timesteps
        if lengths is not None:
            pooled = torch.stack([
                out[i, :lengths[i]].mean(dim=0) for i in range(len(lengths))
            ])
        else:
            pooled = out.mean(dim=1)   # (B, 2*H)

        return self.classifier(pooled)   # (B, 1)

    def predict(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """Sigmoid-thresholded binary prediction."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x, lengths))

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# =============================================================================
# SECTION 5: FRAME EXTRACTION AND OPTICAL FLOW
# =============================================================================

def extract_frames(
    video_path: str,
    out_dir: str,
    fps: int = FPS_EXTRACT,
) -> list:
    """
    Extract frames from a video at `fps` frames-per-second using OpenCV.

    Saves frames as JPEG to out_dir.
    Returns sorted list of saved frame paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [extract_frames] Cannot open: {video_path}")
        return []

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25.0
    frame_interval = max(1, int(round(video_fps / fps)))

    saved = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            fname   = os.path.join(out_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(fname, frame)
            saved.append(fname)
        frame_idx += 1

    cap.release()
    return sorted(saved)


def compute_flow_magnitudes(frame_paths: list) -> list:
    """
    Compute per-frame Farneback optical flow magnitudes.

    For N frames, returns N-1 magnitude values (flow between consecutive frames).
    Prepends 0.0 for the first frame to align with frame scores (length = N).

    Returns:
        list of float — normalised mean flow magnitudes, length = len(frame_paths)
    """
    magnitudes = [0.0]   # first frame has no predecessor

    if len(frame_paths) < 2:
        return magnitudes

    prev_gray = cv2.cvtColor(cv2.imread(frame_paths[0]), cv2.COLOR_BGR2GRAY)

    for path in frame_paths[1:]:
        curr_frame = cv2.imread(path)
        if curr_frame is None:
            magnitudes.append(0.0)
            continue
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray,
            None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitudes.append(float(mag.mean()))
        prev_gray = curr_gray

    # Normalise by max magnitude across the sequence (avoid div-by-zero)
    max_mag = max(magnitudes) if max(magnitudes) > 0 else 1.0
    return [m / max_mag for m in magnitudes]


@torch.no_grad()
def score_frames_module1(
    frame_paths: list,
    module1_model: nn.Module,
    device: torch.device,
    batch_size: int = 32,
) -> list:
    """
    Score a list of frame image paths using the loaded Module 1 model.

    Returns:
        list of float — P(fake) for each frame, values in [0, 1]
    """
    module1_model.eval()
    scores = []

    for i in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                img = Image.fromarray(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
            tensors.append(FRAME_TRANSFORM(img))

        batch = torch.stack(tensors).to(device)
        with autocast():
            out   = module1_model(batch)
            probs = torch.softmax(out["logits"], dim=1)[:, 1]   # P(fake)
        scores.extend(probs.cpu().tolist())

    return scores


# =============================================================================
# SECTION 6: FACEFORENSICS++ DATASET
# =============================================================================
# Expected Drive layout (user uploads):
#   MyDrive/DeepProvenance/ff++/
#       real/   *.mp4  (original sequences, c40 compressed)
#       fake/   *.mp4  (manipulated sequences, c40 compressed)
#
# This script:
#   1. Copies videos from Drive to local /content/data/ff++/
#   2. Extracts frames and caches per-video feature sequences to .npz files
#   3. Loads those .npz feature sequences at training time
#
# Each .npz stores:
#   scores  — (T,) float32 frame scores from Module 1
#   flows   — (T,) float32 normalised flow magnitudes
#   label   — int  0=real, 1=fake
# =============================================================================

CACHE_DIR = f'{DATA_DIR}/ff_features'


def _copy_ff_from_drive():
    """Copy FF++ videos from Drive to local storage if not already present."""
    for cls in ("real", "fake"):
        local_cls = os.path.join(FF_LOCAL_DIR, cls)
        drive_cls = os.path.join(FF_DRIVE_DIR, cls)
        os.makedirs(local_cls, exist_ok=True)

        if not os.path.isdir(drive_cls):
            print(f"  [FF++] WARNING: {drive_cls} not found on Drive.")
            print(f"         Upload FF++ c40 videos to {FF_DRIVE_DIR}/{{real,fake}}/")
            continue

        existing = set(os.listdir(local_cls))
        videos   = [f for f in os.listdir(drive_cls) if f.endswith(".mp4")]
        to_copy  = [v for v in videos if v not in existing]

        if to_copy:
            print(f"  [FF++] Copying {len(to_copy)} {cls} videos from Drive ...")
            for v in tqdm(to_copy, desc=f"  Copying {cls}", leave=False):
                shutil.copy2(os.path.join(drive_cls, v), os.path.join(local_cls, v))
        else:
            print(f"  [FF++] {cls} videos already local ({len(existing)} files)")


def _load_module1(device: torch.device) -> nn.Module:
    """Load Module 1 DualStreamClassifier from checkpoint."""
    ckpt_path = MODULE1_LOCAL if os.path.isfile(MODULE1_LOCAL) else MODULE1_CKPT
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Module 1 checkpoint not found at:\n"
            f"  {MODULE1_LOCAL}\n  {MODULE1_CKPT}\n"
            "Run colab_train_module1.py first and ensure checkpoint is on Drive."
        )
    model = DualStreamClassifier(num_classes=2, pretrained=False)
    state = torch.load(ckpt_path, map_location=device)
    sd    = state.get("model_state_dict", state)
    model.load_state_dict(sd)
    model.to(device).eval()
    print(f"  [Module1] Loaded from {ckpt_path}")
    return model


def build_feature_cache(device: torch.device, max_per_class: int = 200):
    """
    Extract frames + compute features for each video; save as .npz files.
    Skips videos that already have a .npz in CACHE_DIR.

    Args:
        device        — cuda device for Module 1 scoring
        max_per_class — cap per class to avoid OOM (set None for all)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    module1 = _load_module1(device)

    for label_int, cls in enumerate(("real", "fake")):
        cls_dir = os.path.join(FF_LOCAL_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"  [Cache] Skipping missing dir: {cls_dir}")
            continue

        videos = sorted(glob.glob(os.path.join(cls_dir, "*.mp4")))
        if max_per_class:
            videos = videos[:max_per_class]

        print(f"\n  [Cache] Processing {len(videos)} {cls} videos ...")

        for vid_path in tqdm(videos, desc=f"  {cls}", dynamic_ncols=True):
            vid_name  = os.path.splitext(os.path.basename(vid_path))[0]
            cache_npz = os.path.join(CACHE_DIR, f"{cls}_{vid_name}.npz")

            if os.path.isfile(cache_npz):
                continue   # already cached

            # Extract frames
            frame_dir   = os.path.join(FRAMES_DIR, cls, vid_name)
            frame_paths = extract_frames(vid_path, frame_dir, fps=FPS_EXTRACT)

            if len(frame_paths) == 0:
                continue

            # Trim to MAX_SEQ_LEN
            frame_paths = frame_paths[:MAX_SEQ_LEN]

            # Score frames with Module 1
            scores = score_frames_module1(frame_paths, module1, device)

            # Optical flow magnitudes
            flows = compute_flow_magnitudes(frame_paths)

            # Align lengths
            min_len = min(len(scores), len(flows))
            scores  = scores[:min_len]
            flows   = flows[:min_len]

            np.savez_compressed(
                cache_npz,
                scores=np.array(scores, dtype=np.float32),
                flows=np.array(flows,   dtype=np.float32),
                label=np.int32(label_int),
            )

    print(f"\n  [Cache] Feature cache complete: {CACHE_DIR}")


class FFPlusPlusDataset(Dataset):
    """
    Loads pre-computed feature sequences from the CACHE_DIR.

    Each .npz contains:
        scores — (T,) frame-level P(fake) from Module 1
        flows  — (T,) normalised optical flow magnitudes
        label  — 0=real, 1=fake

    __getitem__ returns:
        features — (MAX_SEQ_LEN, 2) float32 tensor (zero-padded if T < MAX_SEQ_LEN)
        length   — int, actual sequence length (for LSTM mean-pooling)
        label    — int tensor (0 or 1)
    """

    def __init__(self, cache_dir: str = CACHE_DIR, max_seq_len: int = MAX_SEQ_LEN):
        self.max_seq_len = max_seq_len
        self.samples     = []

        for npz_file in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
            self.samples.append(npz_file)

        print(f"  [FFPlusPlusDataset] {len(self.samples)} sequences loaded from {cache_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        data   = np.load(self.samples[idx])
        scores = data["scores"].astype(np.float32)
        flows  = data["flows"].astype(np.float32)
        label  = int(data["label"])

        T = min(len(scores), self.max_seq_len)

        # Stack into (T, 2)
        seq = np.stack([scores[:T], flows[:T]], axis=1)   # (T, 2)

        # Zero-pad to max_seq_len
        padded = np.zeros((self.max_seq_len, 2), dtype=np.float32)
        padded[:T] = seq

        return (
            torch.from_numpy(padded),    # (MAX_SEQ_LEN, 2)
            T,                            # actual length (int)
            torch.tensor(label, dtype=torch.long),
        )


# =============================================================================
# SECTION 7: DATALOADERS — get_dataloaders()
# =============================================================================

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
    Build train/val/test DataLoaders from cached FF++ feature sequences.

    Returns: train_loader, val_loader, test_loader
    """
    full_ds = FFPlusPlusDataset(CACHE_DIR, MAX_SEQ_LEN)

    if len(full_ds) == 0:
        raise RuntimeError(
            "Feature cache is empty. Run build_feature_cache() first."
        )

    n       = len(full_ds)
    n_test  = max(1, int(n * test_split))
    n_val   = max(1, int(n * val_split))
    n_train = n - n_val - n_test

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test], generator=gen
    )

    def collate_fn(batch):
        seqs, lengths, labels = zip(*batch)
        return (
            torch.stack(seqs),
            torch.tensor(lengths, dtype=torch.long),
            torch.stack(labels),
        )

    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=True, collate_fn=collate_fn)
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kw)

    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")
    return train_loader, val_loader, test_loader


# =============================================================================
# SECTION 8: TRAINING LOOP — train_model()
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
    Train TemporalLSTM with BCEWithLogitsLoss, mixed precision, and early stopping.

    Prints per epoch:
        Epoch X/20 | Loss: X.XXXX | Val Loss: X.XXXX | Val Acc: XX.XX% | Saved: YES/NO

    Returns history dict: {train_loss, val_loss, val_acc, best_epoch}
    """
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, verbose=True
    )
    scaler = GradScaler()

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "best_epoch": 0}
    best_val_acc     = 0.0
    epochs_no_improv = 0

    print("\n" + "=" * 60)
    print("  Training Temporal LSTM — Module 4")
    print(f"  Epochs: {num_epochs}  |  LR: {lr}  |  Patience: {patience}")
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

        for seqs, lengths, labels in bar:
            seqs    = seqs.to(device,    non_blocking=True)   # (B, T, 2)
            lengths = lengths.to(device, non_blocking=True)
            labels  = labels.float().to(device, non_blocking=True).unsqueeze(1)   # (B, 1)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(seqs, lengths)                  # (B, 1)
                loss   = criterion(logits, labels)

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
        val_loss  = 0.0
        all_preds = []
        all_labels_np = []

        with torch.no_grad():
            for seqs, lengths, labels in tqdm(
                val_loader,
                desc=f"Epoch {epoch:02d}/{num_epochs} [Val]  ",
                leave=False,
                dynamic_ncols=True,
            ):
                seqs    = seqs.to(device,    non_blocking=True)
                lengths = lengths.to(device, non_blocking=True)
                labels_dev = labels.float().to(device).unsqueeze(1)

                with autocast():
                    logits = model(seqs, lengths)
                    loss   = criterion(logits, labels_dev)

                val_loss += loss.item()
                preds = (torch.sigmoid(logits) >= 0.5).long().squeeze(1).cpu().tolist()
                all_preds.extend(preds)
                all_labels_np.extend(labels.tolist())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_acc      = accuracy_score(all_labels_np, all_preds) * 100.0

        scheduler.step(val_acc)

        # ── Checkpoint ────────────────────────────────────────────────────
        saved = False
        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            epochs_no_improv = 0
            history["best_epoch"] = epoch
            state = {
                "epoch":               epoch,
                "model_state_dict":    model.state_dict(),
                "optimizer_state_dict":optimizer.state_dict(),
                "val_acc":             val_acc,
                "val_loss":            avg_val_loss,
            }
            _save_checkpoint(state, local_ckpt, drive_ckpt)
            saved = True
        else:
            epochs_no_improv += 1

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

        if epochs_no_improv >= patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs).")
            break

    print("\n" + "=" * 60)
    print(f"  Training complete. Best Val Acc: {best_val_acc:.2f}% "
          f"(epoch {history['best_epoch']})")
    print("=" * 60)
    return history


# =============================================================================
# SECTION 9: EVALUATION — evaluate_model()
# =============================================================================

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    checkpoint_path: str = BEST_CKPT_LOCAL,
) -> dict:
    """
    Load best checkpoint and report test accuracy and F1.
    """
    print("\n" + "=" * 60)
    print("  Evaluation — Module 4")
    print("=" * 60)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train_model() first."
        )

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print(f"  Loaded: epoch={state.get('epoch','?')}  "
          f"val_acc={state.get('val_acc', float('nan')):.2f}%")

    model.to(device)
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for seqs, lengths, labels in tqdm(test_loader, desc="  Evaluating", dynamic_ncols=True):
            seqs    = seqs.to(device,    non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            with autocast():
                logits = model(seqs, lengths)
            probs = torch.sigmoid(logits).squeeze(1).cpu().tolist()
            preds = [int(p >= 0.5) for p in probs]

            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
            all_probs.extend(probs)

    acc = accuracy_score(all_labels, all_preds) * 100.0
    f1  = f1_score(all_labels, all_preds, average="binary", zero_division=0)

    print(f"\n  Test Accuracy : {acc:.2f}%")
    print(f"  Test F1       : {f1:.4f}")

    return {"accuracy": float(acc), "f1": float(f1)}


# =============================================================================
# SECTION 10: TIMELINE VISUALIZATION — save_timeline()
# =============================================================================

def save_timeline(
    cache_dir: str = CACHE_DIR,
    local_path: str = TIMELINE_LOCAL,
    drive_path: str = TIMELINE_DRIVE,
    n_samples: int = 3,
    seed: int = SEED,
):
    """
    Save a multi-row timeline plot showing per-frame scores and flow magnitudes
    for `n_samples` videos (mixture of real and fake).

    Layout per row:
        Top subplot  — frame_score (P(fake) from Module 1), coloured by label
        Bottom subplot — normalised optical flow magnitude
    """
    npz_files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    if len(npz_files) == 0:
        print("  [Timeline] No cached sequences found — skipping visualization.")
        return

    rng   = random.Random(seed)
    picks = rng.sample(npz_files, min(n_samples, len(npz_files)))

    fig, axes = plt.subplots(
        n_samples, 2,
        figsize=(14, 3.5 * n_samples),
        gridspec_kw={"hspace": 0.55, "wspace": 0.25},
    )
    if n_samples == 1:
        axes = [axes]

    for row, npz_path in enumerate(picks):
        data    = np.load(npz_path)
        scores  = data["scores"]
        flows   = data["flows"]
        label   = int(data["label"])
        vid_name = os.path.basename(npz_path).replace(".npz", "")
        color   = "#E84C4C" if label == 1 else "#4C9BE8"
        tag     = "FAKE" if label == 1 else "REAL"
        T       = len(scores)
        frames  = np.arange(T)

        # Frame score subplot
        ax_score = axes[row][0]
        ax_score.fill_between(frames, scores, alpha=0.25, color=color)
        ax_score.plot(frames, scores, color=color, linewidth=1.5)
        ax_score.axhline(0.5, color="gray", linewidth=0.8, linestyle="--")
        ax_score.set_ylim(0, 1)
        ax_score.set_ylabel("P(fake)", fontsize=9)
        ax_score.set_title(f"[{tag}] {vid_name}\nFrame Scores (Module 1)", fontsize=9)
        ax_score.set_xlabel("Frame index (@ 1fps)", fontsize=8)

        # Optical flow subplot
        ax_flow = axes[row][1]
        ax_flow.fill_between(frames, flows, alpha=0.25, color="#8B4CE8")
        ax_flow.plot(frames, flows, color="#8B4CE8", linewidth=1.5)
        ax_flow.set_ylim(0, 1.05)
        ax_flow.set_ylabel("Flow mag (norm)", fontsize=9)
        ax_flow.set_title(f"[{tag}] {vid_name}\nOptical Flow Magnitude", fontsize=9)
        ax_flow.set_xlabel("Frame index (@ 1fps)", fontsize=8)

    fig.suptitle(
        "DeepProvenance — Module 4: Per-Frame Analysis",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    fig.savefig(local_path, dpi=150, bbox_inches="tight")
    print(f"  Timeline saved : {local_path}")
    plt.close(fig)

    if os.path.isdir('/content/drive'):
        os.makedirs(os.path.dirname(drive_path), exist_ok=True)
        shutil.copy2(local_path, drive_path)
        print(f"  Drive copy     : {drive_path}")


# =============================================================================
# SECTION 11: main()
# =============================================================================

def main():
    """
    Full Module 4 pipeline:
      1.  GPU check
      2.  Copy FF++ videos from Drive to local storage
      3.  Build feature cache (frame extraction, Module 1 scoring, optical flow)
      4.  Build DataLoaders from cached sequences
      5.  Build Bidirectional LSTM model
      6.  Train (20 epochs, AMP, early stopping on val accuracy)
      7.  Evaluate on test set (accuracy, F1)
      8.  Save per-frame timeline visualization
      9.  Print final summary

    Run with: !python colab_train_module4.py

    Pre-conditions:
      - Google Drive mounted
      - FF++ c40 .mp4 files uploaded to Drive/MyDrive/DeepProvenance/ff++/{real,fake}/
      - Module 1 checkpoint at Drive/MyDrive/DeepProvenance/checkpoints/module1_best.pth
    """
    t_start = time.time()

    print("\n" + "=" * 60)
    print("  DeepProvenance — Module 4")
    print("  Temporal LSTM Video Deepfake Detector")
    print("=" * 60)

    # 1. GPU
    device = check_gpu()

    # 2. Directories
    for d in [LOCAL_CKPT_DIR, DATA_DIR, FF_LOCAL_DIR,
              FRAMES_DIR, CACHE_DIR]:
        os.makedirs(d, exist_ok=True)

    if os.path.isdir('/content/drive'):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print(f"  Drive mounted : {DRIVE_PATH}")
    else:
        print("  Drive NOT mounted — cannot access FF++ videos or Module 1 checkpoint.")
        print("  Mount: from google.colab import drive; drive.mount('/content/drive')")
        sys.exit(1)

    # Copy Module 1 checkpoint locally for fast access
    if not os.path.isfile(MODULE1_LOCAL) and os.path.isfile(MODULE1_CKPT):
        os.makedirs(LOCAL_CKPT_DIR, exist_ok=True)
        shutil.copy2(MODULE1_CKPT, MODULE1_LOCAL)
        print(f"  Module 1 ckpt copied locally: {MODULE1_LOCAL}")

    # 3. Copy FF++ from Drive
    print("\n  Copying FF++ videos from Drive ...")
    _copy_ff_from_drive()

    # 4. Build feature cache
    print("\n  Building feature cache (frame scores + optical flow) ...")
    build_feature_cache(device=device, max_per_class=200)

    # 5. DataLoaders
    print("\n" + "=" * 60)
    print("  Building DataLoaders")
    print("=" * 60)
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE, num_workers=2
    )

    # 6. Model
    print("\n" + "=" * 60)
    print("  Building Model")
    print("=" * 60)
    model  = TemporalLSTM(
        input_size=2,
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        dropout=LSTM_DROPOUT,
    )
    params = model.count_parameters()
    print(f"  Architecture : BiLSTM (hidden={LSTM_HIDDEN}, layers={LSTM_LAYERS}) → FC → 1")
    print(f"  Input        : [frame_score, flow_magnitude]  per timestep")
    print(f"  Total params : {params['total']:,}")
    print(f"  Trainable    : {params['trainable']:,}")

    # 7. Train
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

    # 8. Evaluate
    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        checkpoint_path=BEST_CKPT_LOCAL,
    )

    # 9. Timeline visualization
    save_timeline(
        cache_dir=CACHE_DIR,
        local_path=TIMELINE_LOCAL,
        drive_path=TIMELINE_DRIVE,
        n_samples=3,
    )

    # 10. Save history JSON
    history_path = f'{LOCAL_CKPT_DIR}/module4_history.json'
    with open(history_path, "w") as f:
        json.dump({"history": history, "metrics": metrics}, f, indent=2)
    if os.path.isdir('/content/drive'):
        shutil.copy2(history_path, f'{CHECKPOINT_DIR}/module4_history.json')

    # 11. Final summary
    t_elapsed = time.time() - t_start
    h, rem    = divmod(int(t_elapsed), 3600)
    m, s      = divmod(rem, 60)
    best_acc  = max(history["val_acc"]) if history["val_acc"] else float("nan")

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY — DeepProvenance Module 4")
    print("=" * 60)
    print(f"  Total time        : {h:02d}h {m:02d}m {s:02d}s")
    print(f"  Best Val Accuracy : {best_acc:.2f}%  (epoch {history['best_epoch']}/{NUM_EPOCHS})")
    print(f"  Test Accuracy     : {metrics['accuracy']:.2f}%")
    print(f"  Test F1           : {metrics['f1']:.4f}")
    print()
    print(f"  Checkpoint (local): {BEST_CKPT_LOCAL}")
    if os.path.isdir('/content/drive'):
        print(f"  Checkpoint (Drive): {BEST_CKPT_DRIVE}")
        print(f"  Timeline plot     : {TIMELINE_DRIVE}")
        print(f"  History JSON      : {CHECKPOINT_DIR}/module4_history.json")
    print()
    print("  ─────────────────────────────────────────────────────")
    print("  Next step:")
    print("  Download temporal_lstm_best.pth to your local")
    print("  DeepProvenance/checkpoints/ folder")
    print("  ─────────────────────────────────────────────────────")
    print("=" * 60)
    print("  Module 4 complete.")
    print("=" * 60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
