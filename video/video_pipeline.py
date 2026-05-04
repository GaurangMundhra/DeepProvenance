"""
video/video_pipeline.py
MODULE 4 — End-to-End Video Deepfake Detection Pipeline

Pipeline:
  1. Extract frames at target FPS using frame_extractor.py
  2. Score each frame with Module 1 (DualStreamClassifier)
  3. Compute optical flow features between consecutive frames
  4. Build feature sequence and run TemporalLSTM
  5. Generate timeline chart
  6. Return unified result dict
"""

import sys
import tempfile
import shutil
import numpy as np
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.dual_stream_classifier import DualStreamClassifier
from models.temporal_lstm import TemporalLSTM
from video.frame_extractor import extract_frames, get_video_thumbnail
from video.optical_flow import compute_flow_sequence, detect_flow_anomalies
from utils.fft_transform import compute_fft_features
from utils.timeline_chart import generate_timeline_chart, compute_flagged_frames
from utils.heatmap_overlay import pil_to_b64


def build_frame_features(
    frame_arrays: List[np.ndarray],
    frame_scores: List[float],
    flow_metrics: List[dict],
) -> np.ndarray:
    """
    Assemble the per-frame feature matrix for the LSTM.

    Args:
        frame_arrays  — list of (H, W, 3) uint8 RGB arrays
        frame_scores  — list of per-frame P(REAL) scores
        flow_metrics  — list of flow metric dicts

    Returns:
        (T, 5) float32 numpy array
    """
    import cv2
    features = []
    for i, (frame, score, flow) in enumerate(zip(frame_arrays, frame_scores, flow_metrics)):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Edge density
        edges = cv2.Canny(gray, 100, 200)
        edge_d = float(edges.mean() / 255.0)

        # Brightness variance
        bright_var = float(gray.var() / (255.0 ** 2))

        # Normalize flow features
        flow_mag    = min(float(flow["flow_magnitude"]) / 30.0, 1.0)
        flow_incons = min(float(flow["flow_inconsistency"]) / 20.0, 1.0)

        features.append([score, flow_mag, flow_incons, edge_d, bright_var])

    return np.array(features, dtype=np.float32)


def score_frames_with_classifier(
    frame_arrays: List[np.ndarray],
    classifier: DualStreamClassifier,
    device: str,
) -> List[float]:
    """Score each frame with Module 1, return P(REAL) per frame."""
    pixel_transform = transforms.Compose([
        transforms.Resize((config.CLASSIFIER_IMAGE_SIZE, config.CLASSIFIER_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    scores = []
    classifier.eval()
    with torch.no_grad():
        for frame_rgb in frame_arrays:
            pil_img = Image.fromarray(frame_rgb)
            pixel_t = pixel_transform(pil_img).unsqueeze(0).to(device)
            fft_t   = compute_fft_features(pil_img, size=config.CLASSIFIER_IMAGE_SIZE).unsqueeze(0).to(device)
            out     = classifier(pixel_t, fft_t)
            probs   = torch.softmax(out["logits"], dim=-1)
            real_prob = float(probs[0, 0].item())  # P(REAL)
            scores.append(real_prob)

    return scores


def run_video_pipeline(
    video_path: str,
    classifier_checkpoint: str = None,
    temporal_checkpoint: str = None,
    device: str = None,
) -> dict:
    """
    Run the complete video deepfake detection pipeline.

    Args:
        video_path             — Path to input video file
        classifier_checkpoint  — Path to dual_stream_best.pth (Module 1)
        temporal_checkpoint    — Path to temporal_lstm_best.pth (Module 4)
        device                 — 'cuda' or 'cpu'

    Returns:
        dict with keys:
            verdict          — 'REAL' or 'FAKE'
            fake_probability — float [0,1]
            frame_scores     — list of per-frame P(REAL) values
            flagged_frames   — list of suspicious frame indices
            flagged_timestamps — list of timestamps in seconds
            flow_metrics     — list of per-frame flow dicts
            timeline_b64     — base64 PNG timeline chart
            thumbnail_b64    — base64 PNG of video thumbnail
            video_metadata   — fps, duration, etc.
            confidence       — overall confidence [0,1]
    """
    if device is None:
        device = config.DEVICE

    # ── Load Models ────────────────────────────────────────────────────────
    classifier = DualStreamClassifier(num_classes=config.CLASSIFIER_NUM_CLASSES)
    if classifier_checkpoint and Path(classifier_checkpoint).exists():
        state = torch.load(classifier_checkpoint, map_location=device)
        classifier.load_state_dict(
            state["model_state_dict"] if "model_state_dict" in state else state
        )
    classifier.to(device).eval()

    temporal_model = TemporalLSTM(feature_dim=TemporalLSTM.FEATURE_DIM)
    if temporal_checkpoint and Path(temporal_checkpoint).exists():
        state = torch.load(temporal_checkpoint, map_location=device)
        temporal_model.load_state_dict(
            state["model_state_dict"] if "model_state_dict" in state else state
        )
    temporal_model.to(device).eval()

    # ── Extract Frames ─────────────────────────────────────────────────────
    tmp_dir = tempfile.mkdtemp(prefix="deepprov_vid_")
    try:
        frame_paths, video_metadata = extract_frames(
            video_path,
            output_dir=tmp_dir,
            target_fps=config.VIDEO_FPS,
            max_frames=config.VIDEO_MAX_FRAMES,
        )

        import cv2
        frame_arrays = []
        for fp in frame_paths:
            img = cv2.imread(fp)
            if img is not None:
                frame_arrays.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not frame_arrays:
            return _error_result("No frames could be extracted from video")

        # ── Score Frames ───────────────────────────────────────────────────
        frame_scores = score_frames_with_classifier(frame_arrays, classifier, device)

        # ── Optical Flow ───────────────────────────────────────────────────
        flow_metrics = compute_flow_sequence(frame_arrays)

        # ── Build Feature Sequence ─────────────────────────────────────────
        feat_arr = build_frame_features(frame_arrays, frame_scores, flow_metrics)

        # Pad/truncate to TEMPORAL_SEQ_LEN
        T = config.TEMPORAL_SEQ_LEN
        if len(feat_arr) >= T:
            feat_seq = feat_arr[:T]
            seq_len  = T
        else:
            pad = np.zeros((T - len(feat_arr), feat_arr.shape[1]), dtype=np.float32)
            feat_seq = np.vstack([feat_arr, pad])
            seq_len  = len(feat_arr)

        feat_tensor   = torch.from_numpy(feat_seq).unsqueeze(0).to(device)
        length_tensor = torch.tensor([seq_len])

        # ── Temporal LSTM Inference ────────────────────────────────────────
        with torch.no_grad():
            out = temporal_model(feat_tensor, length_tensor)
            probs = torch.softmax(out["logits"], dim=-1)
            lstm_frame_scores = out["frame_scores"].squeeze(0).cpu().numpy().tolist()
            attn_weights      = out["attn_weights"].squeeze(0).cpu().numpy().tolist()

        fake_prob = float(probs[0, 1].item())
        verdict   = "FAKE" if fake_prob > 0.5 else "REAL"

        # ── Flagged Frames ─────────────────────────────────────────────────
        flagged_frames = compute_flagged_frames(frame_scores, threshold=0.35)
        fps            = config.VIDEO_FPS
        flagged_timestamps = [round(fi / fps, 1) for fi in flagged_frames]

        # ── Timeline Chart ─────────────────────────────────────────────────
        timeline_b64 = generate_timeline_chart(
            frame_scores=frame_scores,
            attn_weights=attn_weights[:len(frame_scores)],
            flagged_frames=flagged_frames,
            fps=fps,
            verdict=verdict,
        )

        # ── Thumbnail ──────────────────────────────────────────────────────
        try:
            thumb = get_video_thumbnail(video_path, timestamp_s=1.0)
            thumbnail_b64 = pil_to_b64(thumb)
        except Exception:
            thumbnail_b64 = ""

        return {
            "verdict":            verdict,
            "fake_probability":   fake_prob,
            "real_probability":   float(1.0 - fake_prob),
            "frame_scores":       frame_scores,
            "lstm_frame_scores":  lstm_frame_scores[:len(frame_scores)],
            "attn_weights":       attn_weights[:len(frame_scores)],
            "flagged_frames":     flagged_frames,
            "flagged_timestamps": flagged_timestamps,
            "flow_metrics":       flow_metrics,
            "timeline_b64":       timeline_b64,
            "thumbnail_b64":      thumbnail_b64,
            "video_metadata":     video_metadata,
            "confidence":         float(abs(fake_prob - 0.5) * 2),
            "num_frames":         len(frame_arrays),
        }

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _error_result(msg: str) -> dict:
    return {
        "verdict": "ERROR",
        "fake_probability": 0.5,
        "real_probability": 0.5,
        "error": msg,
        "frame_scores": [],
        "flagged_frames": [],
        "flagged_timestamps": [],
        "flow_metrics": [],
        "timeline_b64": "",
        "thumbnail_b64": "",
        "video_metadata": {},
        "confidence": 0.0,
        "num_frames": 0,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = run_video_pipeline(sys.argv[1])
        print(f"[VideoPipeline] Verdict: {result['verdict']}")
        print(f"[VideoPipeline] Fake probability: {result['fake_probability']:.3f}")
        print(f"[VideoPipeline] Frames analyzed: {result['num_frames']}")
        print(f"[VideoPipeline] Flagged frames: {result['flagged_frames']}")
    else:
        print("Usage: python video_pipeline.py <video_path>")
