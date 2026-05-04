"""
evaluate/eval_localization.py
MODULE 2 Evaluation — ELA U-Net Manipulation Localization

Computes: IoU, pixel-level F1, precision, recall over CASIA validation set.
"""

import sys
import json
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.ela_unet import ELAUNet
from train.train_localization import CASIADataset


@torch.no_grad()
def evaluate(checkpoint_path: str = None, data_root: str = None, save_dir: str = None):
    device = config.DEVICE
    save_dir = Path(save_dir or config.OUTPUTS_DIR)

    model = ELAUNet()
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state.get("model_state_dict", state))
        print(f"[Eval] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[Eval] WARNING: No checkpoint — using random weights")
    model.to(device).eval()

    if data_root is None:
        data_root = str(config.CASIA_DIR)

    val_ds = CASIADataset(data_root, split="val", img_size=config.UNET_IMAGE_SIZE)
    loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2)

    all_iou, all_f1, all_prec, all_rec = [], [], [], []

    for x, y in tqdm(loader, desc="Evaluating U-Net"):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds  = (torch.sigmoid(logits) > 0.5).float()

        # Per-sample metrics
        for i in range(len(x)):
            p = preds[i].cpu().numpy().flatten()
            g = y[i].cpu().numpy().flatten()
            tp = (p * g).sum()
            fp = (p * (1-g)).sum()
            fn = ((1-p) * g).sum()
            tn = ((1-p) * (1-g)).sum()
            iou  = tp / (tp + fp + fn + 1e-6)
            prec = tp / (tp + fp + 1e-6)
            rec  = tp / (tp + fn + 1e-6)
            f1   = 2 * prec * rec / (prec + rec + 1e-6)
            all_iou.append(iou)
            all_f1.append(f1)
            all_prec.append(prec)
            all_rec.append(rec)

    metrics = {
        "mean_iou":       float(np.mean(all_iou)),
        "pixel_f1":       float(np.mean(all_f1)),
        "pixel_precision":float(np.mean(all_prec)),
        "pixel_recall":   float(np.mean(all_rec)),
    }

    print(f"\n[Localization Eval]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    with open(save_dir / "eval_localization.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    evaluate(
        checkpoint_path=str(config.UNET_CKPT),
        save_dir=str(config.OUTPUTS_DIR),
    )
