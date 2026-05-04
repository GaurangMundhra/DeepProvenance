"""
video/optical_flow.py
Farneback optical flow computation for Module 4.

Computes per-frame flow magnitude and temporal inconsistency metrics.
Deepfakes often have broken optical flow consistency because the manipulated
facial region moves differently from the background or has different texture
dynamics that disrupt temporal coherence.
"""

import sys
import numpy as np
from pathlib import Path
from typing import List, Tuple

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def compute_farneback_flow(
    frame1: np.ndarray,
    frame2: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Compute Farneback optical flow between two consecutive frames.

    Args:
        frame1, frame2 — (H, W, 3) uint8 RGB frames

    Returns:
        flow       — (H, W, 2) float32 flow field
        magnitude  — mean flow magnitude (scalar)
        inconsistency — std of flow magnitude (spatial variance, forgery signal)
    """
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2,
        None,
        pyr_scale=0.5,   # pyramid scale
        levels=3,        # number of pyramid levels
        winsize=15,      # averaging window size
        iterations=3,    # iterations per pyramid level
        poly_n=5,        # pixel neighborhood for polynomial expansion
        poly_sigma=1.2,  # std of Gaussian for polynomial expansion
        flags=0,
    )

    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    magnitude     = float(mag.mean())
    inconsistency = float(mag.std())    # High std → spatially inconsistent flow → forgery signal

    return flow, magnitude, inconsistency


def compute_flow_sequence(
    frames: List[np.ndarray],
) -> List[dict]:
    """
    Compute optical flow for a sequence of frames.

    Args:
        frames — list of (H, W, 3) uint8 RGB numpy arrays

    Returns:
        List of per-frame dicts with:
            flow_magnitude    — mean flow magnitude to next frame
            flow_inconsistency — spatial variance of flow (forgery signal)
            temporal_diff     — pixel-level absolute difference
    """
    metrics = []
    for i in range(len(frames)):
        if i == 0:
            metrics.append({
                "flow_magnitude":    0.0,
                "flow_inconsistency": 0.0,
                "temporal_diff":     0.0,
            })
            continue

        flow, mag, incons = compute_farneback_flow(frames[i - 1], frames[i])

        # Temporal pixel difference (catches blending artifacts)
        diff = np.abs(
            frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)
        ).mean()

        metrics.append({
            "flow_magnitude":    mag,
            "flow_inconsistency": incons,
            "temporal_diff":     float(diff),
        })

    return metrics


def compute_flow_from_paths(frame_paths: List[str]) -> List[dict]:
    """
    Load frame images from paths and compute optical flow sequence.

    Args:
        frame_paths — list of image file paths

    Returns:
        list of per-frame flow metric dicts
    """
    frames = []
    for path in frame_paths:
        img = cv2.imread(str(path))
        if img is not None:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if len(frames) < 2:
        return [{"flow_magnitude": 0.0, "flow_inconsistency": 0.0, "temporal_diff": 0.0}]

    return compute_flow_sequence(frames)


def detect_flow_anomalies(
    flow_metrics: List[dict],
    mag_threshold: float = 5.0,
    incons_threshold: float = 3.0,
) -> List[int]:
    """
    Detect frames with anomalous optical flow patterns.
    Frames where flow inconsistency is unusually high relative to
    surrounding frames may indicate temporal manipulation.

    Args:
        flow_metrics      — list of per-frame flow dicts
        mag_threshold     — threshold on magnitude change (relative to local mean)
        incons_threshold  — threshold on inconsistency z-score

    Returns:
        List of flagged frame indices
    """
    if len(flow_metrics) < 3:
        return []

    incons_vals = np.array([m["flow_inconsistency"] for m in flow_metrics])
    mag_vals    = np.array([m["flow_magnitude"] for m in flow_metrics])

    # Z-score based anomaly detection
    incons_z = (incons_vals - incons_vals.mean()) / (incons_vals.std() + 1e-6)
    mag_diff  = np.abs(np.diff(mag_vals, prepend=mag_vals[0]))

    flagged = []
    for i in range(len(flow_metrics)):
        if incons_z[i] > incons_threshold or mag_diff[i] > mag_threshold:
            flagged.append(i)

    return flagged


def visualize_flow(
    frame: np.ndarray,
    flow: np.ndarray,
    step: int = 16,
) -> np.ndarray:
    """
    Visualize optical flow as quiver arrows on the frame.

    Args:
        frame — (H, W, 3) uint8 RGB image
        flow  — (H, W, 2) flow field
        step  — spacing between arrows

    Returns:
        (H, W, 3) uint8 annotated frame
    """
    h, w = frame.shape[:2]
    vis = frame.copy()

    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            end_x = int(x + fx)
            end_y = int(y + fy)
            cv2.arrowedLine(vis, (x, y), (end_x, end_y),
                            color=(0, 245, 255), thickness=1, tipLength=0.3)

    return vis


if __name__ == "__main__":
    # Demo with synthetic frames
    np.random.seed(42)
    frames = [np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(10)]
    metrics = compute_flow_sequence(frames)
    print(f"[OpticalFlow] Computed {len(metrics)} frame metrics")
    print(f"[OpticalFlow] Sample: {metrics[1]}")
    flagged = detect_flow_anomalies(metrics)
    print(f"[OpticalFlow] Flagged frames: {flagged}")
