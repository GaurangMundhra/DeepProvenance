"""
models/temporal_lstm.py
MODULE 4 — Temporal LSTM for Video Deepfake Detection

Architecture:
  Input:  Sequence of [frame_authenticity_score, optical_flow_inconsistency]
          feature pairs — shape (B, T, 2)
  Model:  2-layer bidirectional LSTM + attention pooling → binary classification
  Output: REAL / FAKE verdict + per-frame confidence scores

Unique Technique: Models temporal inconsistencies in optical flow as forgery
signals. Deepfakes often have smooth per-frame appearance but broken temporal
consistency in motion — this LSTM captures that sequential pattern.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Temporal Attention Pooling
# ─────────────────────────────────────────────────────────────────────────────
class TemporalAttention(nn.Module):
    """
    Soft attention over LSTM hidden states.
    Allows the model to focus on suspicious timestamps.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out: torch.Tensor) -> tuple:
        """
        Args:
            lstm_out — (B, T, H) LSTM hidden states
        Returns:
            context  — (B, H) attention-weighted context vector
            weights  — (B, T) attention weights (for timeline visualization)
        """
        scores  = self.attn(lstm_out).squeeze(-1)   # (B, T)
        weights = F.softmax(scores, dim=-1)         # (B, T)
        context = (weights.unsqueeze(-1) * lstm_out).sum(dim=1)  # (B, H)
        return context, weights


# ─────────────────────────────────────────────────────────────────────────────
# Temporal LSTM Classifier
# ─────────────────────────────────────────────────────────────────────────────
class TemporalLSTM(nn.Module):
    """
    Bidirectional LSTM + temporal attention for video-level deepfake detection.

    Input features per frame:
        [frame_authenticity_score, optical_flow_magnitude, flow_inconsistency,
         edge_density, brightness_variance]  → feature_dim = 5

    The richer feature set captures multiple forgery signals beyond just the
    classifier score: optical flow helps catch temporal inconsistencies.
    """

    FEATURE_DIM = 5   # per-frame feature vector dimension

    def __init__(
        self,
        feature_dim: int = 5,
        hidden_size: int = config.TEMPORAL_HIDDEN_SIZE,
        num_layers: int = config.TEMPORAL_NUM_LAYERS,
        dropout: float = 0.3,
        num_classes: int = 2,          # REAL / FAKE
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Input projection (normalize heterogeneous features)
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Temporal attention over bidirectional hidden states
        self.attention = TemporalAttention(hidden_dim=hidden_size * 2)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size, num_classes),
        )

        # Per-frame score head (for timeline chart)
        self.frame_scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> dict:
        """
        Args:
            x       — (B, T, feature_dim) per-frame feature sequences
            lengths — (B,) actual sequence lengths before padding (optional)
        Returns:
            logits         — (B, 2) classification logits
            frame_scores   — (B, T) per-frame authenticity scores [0,1]
            attn_weights   — (B, T) temporal attention weights
        """
        # Project features
        projected = self.input_proj(x)                  # (B, T, H)

        # Pack if lengths provided (handles variable-length sequences)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                projected, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out_packed, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out_packed, batch_first=True)
        else:
            lstm_out, _ = self.lstm(projected)          # (B, T, 2H)

        # Temporal attention pooling
        context, attn_weights = self.attention(lstm_out)  # (B, 2H), (B, T)

        # Video-level classification
        logits = self.classifier(context)               # (B, 2)

        # Per-frame scores for timeline visualization
        frame_scores = self.frame_scorer(lstm_out).squeeze(-1)  # (B, T)

        return {
            "logits":       logits,
            "frame_scores": frame_scores,
            "attn_weights": attn_weights,
        }

    def predict(self, x: torch.Tensor) -> dict:
        """Returns verdict and per-frame scores."""
        out   = self.forward(x)
        probs = F.softmax(out["logits"], dim=-1)
        pred  = probs.argmax(dim=-1)
        return {
            "verdict":      "FAKE" if pred.item() == 1 else "REAL",
            "fake_prob":    float(probs[0, 1].item()),
            "real_prob":    float(probs[0, 0].item()),
            "frame_scores": out["frame_scores"].squeeze(0).detach().cpu().numpy().tolist(),
            "attn_weights": out["attn_weights"].squeeze(0).detach().cpu().numpy().tolist(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ─────────────────────────────────────────────────────────────────────────────
def inference_single(video_path: str, checkpoint_path: str = None, device: str = None) -> dict:
    """
    Run the full video pipeline on a single video file.

    Args:
        video_path      — Path to input video
        checkpoint_path — Path to .pth checkpoint (None → random weights)
        device          — 'cuda' or 'cpu'

    Returns:
        dict with keys:
            verdict         — 'REAL' or 'FAKE'
            fake_prob       — probability [0,1]
            frame_scores    — list of per-frame authenticity scores
            flagged_frames  — list of frame indices with score < 0.4
            timeline_b64    — base64 PNG of timeline chart
    """
    from video.video_pipeline import run_video_pipeline

    return run_video_pipeline(video_path, checkpoint_path=checkpoint_path, device=device)


if __name__ == "__main__":
    model = TemporalLSTM(feature_dim=5)
    x = torch.randn(4, 30, 5)  # batch=4, seq_len=30, features=5
    out = model(x)
    print(f"[TemporalLSTM] logits shape: {out['logits'].shape}")
    print(f"[TemporalLSTM] frame_scores shape: {out['frame_scores'].shape}")
    print(f"[TemporalLSTM] attn_weights shape: {out['attn_weights'].shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"[TemporalLSTM] Total parameters: {total:,}")
