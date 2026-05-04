"""
video/frame_extractor.py
Extract frames from video files for Module 4 processing.
Uses OpenCV for efficient frame extraction at configurable FPS.
"""

import os
import sys
import tempfile
import numpy as np
from pathlib import Path
from typing import List, Tuple

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def extract_frames(
    video_path: str,
    output_dir: str = None,
    target_fps: float = None,
    max_frames: int = None,
    return_arrays: bool = False,
) -> Tuple[List[str], dict]:
    """
    Extract frames from a video file at a target FPS.

    Args:
        video_path   — Path to input video file
        output_dir   — Directory to save extracted frames (uses temp if None)
        target_fps   — FPS to extract at (defaults to config.VIDEO_FPS)
        max_frames   — Maximum number of frames to extract
        return_arrays — If True, return numpy arrays instead of saving files

    Returns:
        Tuple of:
            frame_paths — list of saved frame paths (or empty if return_arrays)
            metadata    — dict with video info (fps, duration, total_frames, width, height)
    """
    if target_fps is None:
        target_fps = config.VIDEO_FPS
    if max_frames is None:
        max_frames = config.VIDEO_MAX_FRAMES

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    video_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s   = total_frames / max(video_fps, 1)

    metadata = {
        "video_fps":    video_fps,
        "duration_s":   duration_s,
        "total_frames": total_frames,
        "width":        width,
        "height":       height,
        "extracted_fps": target_fps,
    }

    # Compute frame interval to achieve target FPS
    frame_interval = max(1, int(round(video_fps / target_fps)))

    if output_dir is None and not return_arrays:
        output_dir = tempfile.mkdtemp(prefix="deepprov_frames_")
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    frame_paths  = []
    frame_arrays = []
    frame_count  = 0
    extracted    = 0

    while extracted < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if return_arrays:
                frame_arrays.append(frame_rgb)
            else:
                frame_name = f"frame_{extracted:05d}.jpg"
                frame_path = os.path.join(output_dir, frame_name)
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)

            extracted += 1

        frame_count += 1

    cap.release()

    metadata["extracted_count"] = extracted

    if return_arrays:
        return frame_arrays, metadata
    return frame_paths, metadata


def extract_frames_to_pil(
    video_path: str,
    target_fps: float = None,
    max_frames: int = None,
) -> Tuple[List[Image.Image], dict]:
    """
    Extract frames from a video and return as PIL Images.

    Returns:
        (pil_frames, metadata)
    """
    arrays, metadata = extract_frames(
        video_path, target_fps=target_fps, max_frames=max_frames, return_arrays=True
    )
    pil_frames = [Image.fromarray(arr) for arr in arrays]
    return pil_frames, metadata


def get_video_thumbnail(video_path: str, timestamp_s: float = 1.0) -> Image.Image:
    """
    Extract a single thumbnail frame from a video at a given timestamp.

    Args:
        video_path  — Path to video
        timestamp_s — Time in seconds

    Returns:
        PIL Image of the thumbnail frame
    """
    cap = cv2.VideoCapture(str(video_path))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    target_frame = int(timestamp_s * video_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    cap.release()

    if ret:
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return Image.new("RGB", (224, 224), color=(20, 20, 40))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        video = sys.argv[1]
        frames, meta = extract_frames(video, target_fps=1, max_frames=30)
        print(f"[FrameExtractor] Extracted {len(frames)} frames")
        print(f"[FrameExtractor] Metadata: {meta}")
    else:
        print("Usage: python frame_extractor.py <video_path>")
        # Demo with synthetic test
        print("[FrameExtractor] Module loaded successfully.")
