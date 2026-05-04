"""
evaluate/eval_classifier.py
MODULE 1 Evaluation — Dual-Stream Classifier

Computes: Accuracy, per-class F1, macro ROC-AUC, confusion matrix (saved as PNG).
"""

import sys
import json
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.dual_stream_classifier import DualStreamClassifier
from train.train_classifier import ForensicsDataset
from utils.fft_transform import compute_fft_features


@torch.no_grad()
def evaluate(checkpoint_path: str = None, data_root: str = None, save_dir: str = None):
    device = config.DEVICE
    save_dir = Path(save_dir or config.OUTPUTS_DIR)

    model = DualStreamClassifier(num_classes=config.CLASSIFIER_NUM_CLASSES)
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state.get("model_state_dict", state))
        print(f"[Eval] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[Eval] WARNING: No checkpoint — using random weights")
    model.to(device).eval()

    if data_root is None:
        data_root = str(config.DATA_DIR / "forensics_combined")

    val_ds = ForensicsDataset(data_root, split="val", img_size=config.CLASSIFIER_IMAGE_SIZE)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                        num_workers=2, pin_memory=True)

    all_preds, all_labels, all_probs = [], [], []

    for pixel, fft, labels in tqdm(loader, desc="Evaluating"):
        pixel = pixel.to(device)
        fft   = fft.to(device)
        out   = model(pixel, fft)
        probs = torch.softmax(out["logits"], dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")

    report = classification_report(all_labels, all_preds,
                                   target_names=config.CLASS_NAMES, zero_division=0)

    print(f"\n[Classifier Eval]")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Macro F1 : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\n{report}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#0d0d1a")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_title("Confusion Matrix — Dual-Stream Classifier", color="#00f5ff")
    ax.set_xlabel("Predicted", color="#8e8e93")
    ax.set_ylabel("True", color="#8e8e93")
    plt.tight_layout()
    cm_path = save_dir / "confusion_matrix_classifier.png"
    plt.savefig(cm_path, dpi=150, facecolor="#0d0d1a")
    plt.close()

    metrics = {"accuracy": acc, "macro_f1": f1, "roc_auc": auc}
    with open(save_dir / "eval_classifier.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Eval] Confusion matrix saved: {cm_path}")
    return metrics


if __name__ == "__main__":
    evaluate(
        checkpoint_path=str(config.CLASSIFIER_CKPT),
        save_dir=str(config.OUTPUTS_DIR),
    )
