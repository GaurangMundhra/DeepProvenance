"""
models/fingerprint_encoder.py
MODULE 3 — GAN Fingerprint Attribution via Contrastive Learning

Architecture:
  Backbone: ResNet-50 (pretrained)
  Head:     2-layer MLP projection head → 128-dim L2-normalized embedding
  Training: SimCLR-style NT-Xent contrastive loss

Unique Technique: Each generative model leaves subtle spectral fingerprints.
We build an embedding space where images from the same generator cluster
together. At inference, k-NN on the embedding space attributes which
generator likely produced the image — not just binary real/fake classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Projection Head (SimCLR-style)
# ─────────────────────────────────────────────────────────────────────────────
class ProjectionHead(nn.Module):
    """
    2-layer MLP that maps backbone features to contrastive embedding space.
    Uses L2 normalization so cosine similarity == dot product.
    """

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, dim=-1)   # L2 normalize → unit hypersphere


# ─────────────────────────────────────────────────────────────────────────────
# Fingerprint Encoder
# ─────────────────────────────────────────────────────────────────────────────
class FingerprintEncoder(nn.Module):
    """
    ResNet-50 backbone + projection head for GAN fingerprint contrastive learning.

    During training: uses two augmented views of each image as positive pairs.
    During inference: encodes image to 128-dim embedding for k-NN attribution.
    """

    def __init__(
        self,
        embed_dim: int = config.ENCODER_EMBED_DIM,
        pretrained: bool = True,
    ):
        super().__init__()

        # ResNet-50 backbone (remove final FC layer)
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = tvm.resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])  # up to avgpool
        self.backbone_dim = 2048

        # Projection head for contrastive training
        self.projector = ProjectionHead(
            in_dim=self.backbone_dim,
            hidden_dim=512,
            out_dim=embed_dim,
        )

        # Linear probe head for supervised fine-tuning (optional)
        num_classes = len(config.GENERATOR_CLASSES)
        self.classifier_head = nn.Linear(self.backbone_dim, num_classes)

        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized embedding from image tensor."""
        feat = self.encoder(x)                      # (B, 2048, 1, 1)
        feat = feat.view(feat.size(0), -1)          # (B, 2048)
        return feat

    def project(self, feat: torch.Tensor) -> torch.Tensor:
        """Apply projection head to backbone features."""
        return self.projector(feat)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x — (B, 3, 224, 224) normalized image tensor
        Returns:
            feat       — (B, 2048) backbone features (for k-NN)
            projection — (B, 128)  L2-normalized contrastive embedding
            class_logits — (B, num_classes) linear probe logits
        """
        feat = self.encode(x)
        proj = self.project(feat)
        logits = self.classifier_head(feat)
        return {"feat": feat, "projection": proj, "class_logits": logits}


# ─────────────────────────────────────────────────────────────────────────────
# NT-Xent Loss (Normalized Temperature-scaled Cross Entropy)
# ─────────────────────────────────────────────────────────────────────────────
class NTXentLoss(nn.Module):
    """
    SimCLR contrastive loss.
    For a batch of N image pairs: z_i and z_j are positive pairs.
    Negatives are all other 2(N-1) embeddings in the batch.
    """

    def __init__(self, temperature: float = config.ENCODER_TEMPERATURE):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_i, z_j — (N, D) L2-normalized embeddings of two augmented views
        Returns:
            scalar loss
        """
        N = z_i.size(0)
        # Concatenate: [z_i; z_j] → (2N, D)
        z = torch.cat([z_i, z_j], dim=0)

        # Similarity matrix (2N, 2N)
        sim = torch.mm(z, z.T) / self.temperature

        # Mask out self-similarities
        mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
        sim.masked_fill_(mask, -1e9)

        # Positive pair indices: i ↔ i+N and i+N ↔ i
        labels = torch.cat([
            torch.arange(N, 2 * N, device=z.device),
            torch.arange(0, N, device=z.device),
        ])

        return self.criterion(sim, labels)


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ─────────────────────────────────────────────────────────────────────────────
def inference_single(
    image_path: str,
    checkpoint_path: str = None,
    embeddings_bank: np.ndarray = None,
    labels_bank: np.ndarray = None,
    device: str = None,
) -> dict:
    """
    Run fingerprint encoder on a single image for generator attribution.

    Args:
        image_path      — Path to input image
        checkpoint_path — Path to .pth checkpoint (None → random weights)
        embeddings_bank — (N, D) array of reference embeddings for k-NN
        labels_bank     — (N,) array of generator labels for k-NN
        device          — 'cuda' or 'cpu'

    Returns:
        dict with keys:
            embedding       — 128-dim feature (list)
            attributed_to   — generator class name
            confidence      — k-NN vote confidence [0,1]
            class_probs     — {generator: prob} dict
    """
    from sklearn.neighbors import KNeighborsClassifier
    from utils.tsne_plot import compute_tsne_position

    if device is None:
        device = config.DEVICE

    model = FingerprintEncoder()
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((config.ENCODER_IMAGE_SIZE, config.ENCODER_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)

    embedding = out["projection"].squeeze(0).cpu().numpy()  # (128,)

    # k-NN attribution using reference bank
    result = {"embedding": embedding.tolist()}

    if embeddings_bank is not None and labels_bank is not None:
        knn = KNeighborsClassifier(n_neighbors=config.ENCODER_KNN_K, metric="cosine")
        knn.fit(embeddings_bank, labels_bank)
        pred_label = knn.predict([embedding])[0]
        proba = knn.predict_proba([embedding])[0]
        class_names = knn.classes_

        result["attributed_to"] = str(pred_label)
        result["confidence"] = float(proba.max())
        result["class_probs"] = {str(c): float(p) for c, p in zip(class_names, proba)}
    else:
        # Fall back to linear head when no bank available
        logits = out["class_logits"].squeeze(0).cpu()
        probs  = torch.softmax(logits, dim=0).numpy()
        best   = int(probs.argmax())
        result["attributed_to"] = config.GENERATOR_CLASSES[best]
        result["confidence"]    = float(probs[best])
        result["class_probs"]   = {
            name: float(probs[i]) for i, name in enumerate(config.GENERATOR_CLASSES)
        }

    return result


if __name__ == "__main__":
    model = FingerprintEncoder()
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"[FingerprintEncoder] feat shape: {out['feat'].shape}")
    print(f"[FingerprintEncoder] projection shape: {out['projection'].shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"[FingerprintEncoder] Total parameters: {total:,}")

    # Test NT-Xent loss
    loss_fn = NTXentLoss(temperature=0.07)
    z_i = F.normalize(torch.randn(8, 128), dim=-1)
    z_j = F.normalize(torch.randn(8, 128), dim=-1)
    loss = loss_fn(z_i, z_j)
    print(f"[NTXentLoss] sample loss: {loss.item():.4f}")
