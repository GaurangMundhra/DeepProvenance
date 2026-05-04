"""
evaluate/eval_attribution.py
MODULE 3 Evaluation — GAN Fingerprint Attribution

Computes: k-NN attribution accuracy per generator class, saves t-SNE plot.
"""

import sys
import json
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.fingerprint_encoder import FingerprintEncoder
from train.train_contrastive import FingerprintDataset
from utils.tsne_plot import plot_tsne


@torch.no_grad()
def evaluate(checkpoint_path: str = None, data_root: str = None, save_dir: str = None):
    device = config.DEVICE
    save_dir = Path(save_dir or config.OUTPUTS_DIR)

    model = FingerprintEncoder(embed_dim=config.ENCODER_EMBED_DIM)
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state.get("model_state_dict", state))
        print(f"[Eval] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[Eval] WARNING: No checkpoint — using random weights")
    model.to(device).eval()

    if data_root is None:
        data_root = str(config.DATA_DIR / "fingerprints")

    train_ds = FingerprintDataset(data_root, split="train", img_size=config.ENCODER_IMAGE_SIZE)
    val_ds   = FingerprintDataset(data_root, split="val",   img_size=config.ENCODER_IMAGE_SIZE)

    def extract_embeddings(ds):
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
        embeds, labels = [], []
        for v, _, lab in tqdm(loader, desc="Extracting embeddings", leave=False):
            v = v.to(device)
            z = model(v)["projection"].cpu().numpy()
            embeds.append(z)
            labels.extend(lab.numpy().tolist())
        return np.vstack(embeds), np.array(labels)

    train_embeds, train_labels = extract_embeddings(train_ds)
    val_embeds,   val_labels   = extract_embeddings(val_ds)

    # k-NN attribution
    knn = KNeighborsClassifier(n_neighbors=config.ENCODER_KNN_K, metric="cosine")
    knn.fit(train_embeds, train_labels)
    val_preds = knn.predict(val_embeds)

    acc    = accuracy_score(val_labels, val_preds)
    report = classification_report(
        val_labels, val_preds,
        target_names=config.GENERATOR_CLASSES[:len(set(val_labels))],
        zero_division=0
    )

    print(f"\n[Attribution Eval]")
    print(f"  k-NN Accuracy: {acc:.4f}")
    print(f"\n{report}")

    # t-SNE visualization
    tsne_path = str(save_dir / "tsne_attribution.png")
    label_names = [config.GENERATOR_CLASSES[i] for i in val_labels.tolist()]
    plot_tsne(val_embeds[:500], label_names[:500], save_path=tsne_path,
              title="Generator Fingerprint Embedding Space (t-SNE)")
    print(f"[Eval] t-SNE plot saved: {tsne_path}")

    metrics = {"knn_accuracy": acc}
    with open(save_dir / "eval_attribution.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    evaluate(
        checkpoint_path=str(config.ENCODER_CKPT),
        save_dir=str(config.OUTPUTS_DIR),
    )
