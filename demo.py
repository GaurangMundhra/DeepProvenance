# -*- coding: utf-8 -*-
"""
demo.py -- End-to-End Pipeline Demonstration (Random Weights)

Verifies the full pipeline runs end-to-end without trained checkpoints.
All models use random (untrained) weights — outputs are meaningless but
the pipeline structure and module connections are validated.

Usage:
    python demo.py                      # creates synthetic test image
    python demo.py --image path/to.jpg  # uses real image
    python demo.py --video path/to.mp4  # tests video pipeline
"""

import sys
import argparse
import tempfile
import os
import numpy as np
from pathlib import Path
from PIL import Image

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))
import config


def create_synthetic_image(size: int = 224) -> str:
    """Create a synthetic RGB test image and return its path."""
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    # Add some structure to make it more image-like
    for i in range(0, size, 20):
        arr[i:i+2, :, :] = 200
    img = Image.fromarray(arr)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=config.UPLOADS_DIR)
    img.save(tmp.name, quality=95)
    return tmp.name


def create_synthetic_video() -> str:
    """Create a minimal synthetic test video."""
    try:
        import cv2
    except ImportError:
        print("[Demo] opencv-python not installed. Skipping video demo.")
        return None

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=config.UPLOADS_DIR)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(tmp.name, fourcc, 5, (224, 224))
    for _ in range(15):  # 3 seconds at 5fps
        frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return tmp.name


def run_image_demo(image_path: str):
    print("\n" + "="*60)
    print("  DeepProvenance -- Image Pipeline Demo")
    print("="*60)
    print(f"  Input: {image_path}\n")

    # ── Step 1: FFT ──────────────────────────────────────────────────
    print("[1/7] Testing FFT transform...")
    from utils.fft_transform import compute_fft_features
    img = Image.open(image_path).convert("RGB")
    fft_t = compute_fft_features(img, size=224)
    print(f"      FFT tensor: {fft_t.shape}, range [{fft_t.min():.3f}, {fft_t.max():.3f}] ✓")

    # ── Step 2: ELA ──────────────────────────────────────────────────
    print("[2/7] Testing ELA computation...")
    from utils.ela import compute_ela
    ela = compute_ela(image_path, quality=90, amplify=10)
    print(f"      ELA image: {ela.size}, mode {ela.mode} ✓")

    # ── Step 3: Module 1 (Classifier) ────────────────────────────────
    print("[3/7] Testing Dual-Stream Classifier (random weights)...")
    import torch
    from models.dual_stream_classifier import DualStreamClassifier
    from torchvision import transforms
    model1 = DualStreamClassifier(num_classes=3, pretrained=False)
    model1.eval()
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])
    px_t = t(img).unsqueeze(0)
    fq_t = fft_t.unsqueeze(0)
    with torch.no_grad():
        out1 = model1(px_t, fq_t)
    probs = torch.softmax(out1["logits"], dim=-1)
    pred  = config.CLASS_NAMES[probs.argmax().item()]
    print(f"      Classifier output: {pred} (conf={probs.max().item():.3f}) ✓")

    # ── Step 4: Module 2 (U-Net) ─────────────────────────────────────
    print("[4/7] Testing ELA U-Net Localization (random weights)...")
    from models.ela_unet import ELAUNet
    model2 = ELAUNet()
    model2.eval()
    ela_t = t(ela.resize((512, 512))).unsqueeze(0)
    px_512 = t(img.resize((512, 512))).unsqueeze(0)
    x6 = torch.cat([px_512, ela_t], dim=1)
    with torch.no_grad():
        mask_logits = model2(x6)
    mask = (torch.sigmoid(mask_logits) > 0.5).float()
    print(f"      Mask shape: {mask.shape}, tampered: {mask.mean().item()*100:.1f}% ✓")

    # ── Step 5: Module 3 (Encoder) ───────────────────────────────────
    print("[5/7] Testing Fingerprint Encoder (random weights)...")
    from models.fingerprint_encoder import FingerprintEncoder
    model3 = FingerprintEncoder(embed_dim=128, pretrained=False)
    model3.eval()
    px224 = t(img.resize((224, 224))).unsqueeze(0)
    with torch.no_grad():
        enc_out = model3(px224)
    emb = enc_out["projection"]
    print(f"      Embedding: {emb.shape}, L2-norm: {emb.norm().item():.4f} ✓")

    # ── Step 6: Module 5 (EXIF + Grad-CAM++) ─────────────────────────
    print("[6/7] Testing EXIF Analyzer...")
    from explainability.exif_analyzer import analyze_anomalies
    exif = analyze_anomalies(image_path)
    print(f"      EXIF fields: {len(exif['exif'])}, anomalies: {exif['total_anomalies']} ✓")

    # ── Step 7: Score Fusion + Report ────────────────────────────────
    print("[7/7] Testing Score Fusion + Report Generator...")
    from report.score_fusion import compute_authenticity_score
    from report.report_generator import generate_html_report
    import uuid

    fusion = compute_authenticity_score(
        classifier_result={
            "label": pred, "confidence": float(probs.max().item()),
            "probabilities": {n: float(probs[0, i]) for i, n in enumerate(config.CLASS_NAMES)}
        },
        exif_result=exif,
        is_video=False,
    )
    aid = str(uuid.uuid4())[:8]
    html = generate_html_report(
        analysis_id=aid,
        image_path=image_path,
        fusion_result=fusion,
        classifier_result={"label": pred, "confidence": float(probs.max()), "probabilities": {n: float(probs[0,i]) for i,n in enumerate(config.CLASS_NAMES)}},
        exif_result=exif,
        is_video=False,
    )
    report_path = config.OUTPUTS_DIR / f"demo_report_{aid}.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"      Authenticity Score: {fusion['authenticity_score']}/100 ✓")
    print(f"      Report: {report_path} ✓")

    print("\n" + "="*60)
    print("  [PASS] ALL IMAGE PIPELINE MODULES PASSED")
    print(f"  Authenticity Score: {fusion['authenticity_score']}/100")
    print(f"  Verdict: {fusion['verdict_label']}")
    print("="*60)
    return True


def run_video_demo(video_path: str):
    print("\n" + "="*60)
    print("  DeepProvenance -- Video Pipeline Demo")
    print("="*60)

    print("[1/3] Testing Frame Extractor...")
    from video.frame_extractor import extract_frames
    frames, meta = extract_frames(video_path, target_fps=1, max_frames=5)
    print(f"      Extracted {len(frames)} frames, video FPS={meta.get('video_fps', '?')} ✓")

    print("[2/3] Testing Optical Flow...")
    from video.optical_flow import compute_flow_from_paths, detect_flow_anomalies
    if frames:
        flow_metrics = compute_flow_from_paths(frames)
        flagged = detect_flow_anomalies(flow_metrics)
        print(f"      Flow metrics: {len(flow_metrics)} frames, flagged: {flagged} ✓")

    print("[3/3] Testing Temporal LSTM...")
    import torch
    from models.temporal_lstm import TemporalLSTM
    model4 = TemporalLSTM(feature_dim=5)
    model4.eval()
    feat = torch.randn(1, 5, 5)  # (batch=1, seq=5, features=5)
    with torch.no_grad():
        out = model4(feat)
    verdict = "FAKE" if out["logits"][0, 1] > out["logits"][0, 0] else "REAL"
    print(f"      LSTM verdict: {verdict} ✓")

    # Cleanup frames
    import shutil
    if frames:
        frame_dir = str(Path(frames[0]).parent)
        shutil.rmtree(frame_dir, ignore_errors=True)

    print("\n  ✅ ALL VIDEO PIPELINE MODULES PASSED")
    print("="*60)
    return True


def main():
    parser = argparse.ArgumentParser(description="DeepProvenance demo script")
    parser.add_argument("--image", type=str, default=None, help="Path to test image")
    parser.add_argument("--video", type=str, default=None, help="Path to test video")
    args = parser.parse_args()

    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    print("\n[*] DeepProvenance -- End-to-End Pipeline Demo")
    print("   Using RANDOM weights (no trained checkpoints needed)")
    print(f"   Device: {config.DEVICE}\n")

    img_path = args.image
    if img_path is None:
        print("[Demo] No image provided — creating synthetic test image...")
        img_path = create_synthetic_image(224)
        print(f"[Demo] Synthetic image created: {img_path}")

    run_image_demo(img_path)

    if args.video:
        if args.video.upper() == "AUTO":
            print("\n[Demo] --video AUTO: creating synthetic test video...")
            vid = create_synthetic_video()
            if vid:
                print(f"[Demo] Synthetic video created: {vid}")
                run_video_demo(vid)
                os.unlink(vid)
            else:
                print("[Demo] Skipping video demo (cv2 unavailable).")
        else:
            run_video_demo(args.video)


if __name__ == "__main__":
    main()
