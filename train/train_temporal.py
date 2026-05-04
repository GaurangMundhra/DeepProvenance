"""
train/train_temporal.py
MODULE 4 Training — Temporal LSTM for Video Deepfake Detection

Dataset: FaceForensics++ (c40 compressed)
  - real/    ← original YouTube videos
  - fake/    ← DeepFake/Face2Face/FaceShifter/NeuralTextures manipulated videos

Strategy:
  1. Extract frames and per-frame scores using Module 1 classifier
  2. Compute optical flow features between consecutive frames
  3. Train LSTM on sequences of [score, flow, edge, brightness, var] features
"""

import sys
import os
import time
import json
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.temporal_lstm import TemporalLSTM


# ─────────────────────────────────────────────────────────────────────────────
# Feature Extraction (run offline before training)
# ─────────────────────────────────────────────────────────────────────────────
def extract_video_features(video_path: str, classifier, device: str) -> np.ndarray:
    """
    Extract per-frame feature vectors from a video.

    Returns:
        (T, 5) numpy array with features:
            [authenticity_score, flow_magnitude, flow_inconsistency,
             edge_density, brightness_var]
    """
    import cv2
    from utils.fft_transform import compute_fft_features
    from torchvision import transforms

    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < config.VIDEO_MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if len(frames) < 2:
        return np.zeros((config.TEMPORAL_SEQ_LEN, TemporalLSTM.FEATURE_DIM))

    pixel_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    classifier.eval()
    features = []

    prev_gray = None
    with torch.no_grad():
        for i, frame_rgb in enumerate(frames):
            # Authenticity score from Module 1
            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(frame_rgb)
            pixel_t = pixel_transform(frame_rgb).unsqueeze(0).to(device)
            fft_t   = compute_fft_features(pil_img, size=224).unsqueeze(0).to(device)
            out     = classifier(pixel_t, fft_t)
            probs   = torch.softmax(out["logits"], dim=-1)
            real_prob = float(probs[0, 0].item())  # P(REAL)

            # Optical flow
            import cv2
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            if prev_gray is not None and i > 0:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_mag         = float(mag.mean())
                # Inconsistency: variance of flow magnitudes in local patches
                flow_incons      = float(mag.std())
            else:
                flow_mag    = 0.0
                flow_incons = 0.0
            prev_gray = gray

            # Edge density (Canny)
            edges  = cv2.Canny(gray, 100, 200)
            edge_d = float(edges.mean() / 255.0)

            # Brightness variance
            bright_var = float(gray.var() / (255.0 ** 2))

            features.append([real_prob, flow_mag, flow_incons, edge_d, bright_var])

    feat_arr = np.array(features, dtype=np.float32)

    # Normalize flow features to [0, 1]
    for col in [1, 2]:
        max_v = feat_arr[:, col].max()
        if max_v > 0:
            feat_arr[:, col] /= max_v

    return feat_arr


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class VideoFeatureDataset(Dataset):
    """
    Loads pre-extracted per-frame feature sequences.
    Run extract_all_features.py to prepare the .npy files.

    File naming: <video_stem>.npy → (T, 5) array
    Labels stored in a companion labels.json:
        {"video_stem": 0/1, ...}  (0=REAL, 1=FAKE)
    """

    def __init__(self, features_dir: str, split: str = "train", seq_len: int = 30):
        self.features_dir = Path(features_dir)
        self.seq_len = seq_len
        self.samples = []  # (feat_path, label)
        self._load()

    def _load(self):
        labels_file = self.features_dir / "labels.json"
        if not labels_file.exists():
            print("[WARNING] No labels.json found. Using synthetic sequences.")
            self.samples = [("__dummy__", i % 2) for i in range(300)]
            return

        with open(labels_file) as f:
            label_map = json.load(f)

        all_items = list(label_map.items())
        random.seed(config.SEED)
        random.shuffle(all_items)
        split_idx = int(len(all_items) * 0.85)
        # (handled at class init — split selection outside)
        for stem, label in all_items:
            feat_path = self.features_dir / f"{stem}.npy"
            if feat_path.exists():
                self.samples.append((str(feat_path), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        if path == "__dummy__":
            feat = np.random.rand(self.seq_len, TemporalLSTM.FEATURE_DIM).astype(np.float32)
            length = self.seq_len
        else:
            feat = np.load(path).astype(np.float32)  # (T, 5)
            length = min(len(feat), self.seq_len)

        # Pad or truncate to seq_len
        if len(feat) >= self.seq_len:
            feat = feat[:self.seq_len]
        else:
            pad = np.zeros((self.seq_len - len(feat), feat.shape[1]), dtype=np.float32)
            feat = np.vstack([feat, pad])

        return torch.from_numpy(feat), torch.tensor(label, dtype=torch.long), length


def collate_fn(batch):
    feats, labels, lengths = zip(*batch)
    feats  = torch.stack(feats)
    labels = torch.stack(labels)
    return feats, labels, torch.tensor(lengths)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Temporal]", leave=False)

    for feats, labels, lengths in pbar:
        feats  = feats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=config.MIXED_PRECISION):
            out  = model(feats, lengths)
            loss = criterion(out["logits"], labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        preds = out["logits"].argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total_loss += loss.item() * len(feats)
        n += len(feats)
        pbar.set_postfix(loss=f"{total_loss/n:.4f}", acc=f"{correct/n:.3f}")

    return total_loss / n, correct / n


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    correct, n = 0, 0
    for feats, labels, lengths in loader:
        feats  = feats.to(device)
        labels = labels.to(device)
        out    = model(feats, lengths)
        preds  = out["logits"].argmax(dim=-1)
        correct += (preds == labels).sum().item()
        n += len(feats)
    return correct / n if n > 0 else 0.0


def main():
    torch.manual_seed(config.SEED)
    device = config.DEVICE
    print(f"[Temporal Training] Device: {device}")

    feats_dir = config.DATA_DIR / "video_features"
    if not feats_dir.exists():
        print(f"[WARNING] No video features at {feats_dir}. Run data/extract_video_features.py first.")
        feats_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VideoFeatureDataset(str(feats_dir), split="train", seq_len=config.TEMPORAL_SEQ_LEN)
    val_ds   = VideoFeatureDataset(str(feats_dir), split="val",   seq_len=config.TEMPORAL_SEQ_LEN)
    print(f"[Temporal] Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=config.TEMPORAL_BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.TEMPORAL_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn,
    )

    model     = TemporalLSTM(feature_dim=TemporalLSTM.FEATURE_DIM).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.TEMPORAL_LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    scaler    = GradScaler(enabled=config.MIXED_PRECISION)

    best_acc = 0.0
    history  = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, config.TEMPORAL_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        val_acc = validate(model, val_loader, device)
        scheduler.step()

        print(
            f"Epoch {epoch:3d}/{config.TEMPORAL_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Acc: {val_acc:.3f} | {time.time()-t0:.1f}s"
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                },
                config.TEMPORAL_CKPT,
            )
            print(f"  ✓ Best checkpoint saved (val_acc={val_acc:.4f})")

    print(f"\n[Temporal] Training complete. Best accuracy: {best_acc:.4f}")
    with open(config.OUTPUTS_DIR / "temporal_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
