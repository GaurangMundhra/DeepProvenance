"""
pipeline/full_pipeline.py
Full End-to-End Pipeline Orchestrator

Loads all 4 models, runs them sequentially on an input image or video,
fuses results, and returns a unified analysis dict ready for the Flask API.
"""

import sys
import time
import uuid
import traceback
from pathlib import Path
from typing import Optional, Generator

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.dual_stream_classifier import DualStreamClassifier
from models.ela_unet import ELAUNet
from models.fingerprint_encoder import FingerprintEncoder
from models.temporal_lstm import TemporalLSTM
from utils.fft_transform import compute_fft_features
from utils.ela import compute_ela
from utils.heatmap_overlay import pil_to_b64
from explainability.gradcam_plus import compute_gradcam_overlay
from explainability.exif_analyzer import analyze_anomalies
from report.score_fusion import compute_authenticity_score
from report.report_generator import generate_html_report, save_report
import torch.nn.functional as F
from torchvision import transforms
import numpy as np


class DeepProvenancePipeline:
    """
    Singleton-style pipeline that loads all models once and runs inference
    on demand. Models are cached on the GPU to avoid reload overhead.
    """

    def __init__(self, device: str = None):
        self.device = device or config.DEVICE
        self._classifier     = None
        self._unet           = None
        self._encoder        = None
        self._temporal       = None
        self._embedding_bank = None
        self._embedding_labels = None
        print(f"[Pipeline] Initialized on device: {self.device}")

    def load_models(self, progress_callback=None):
        """Load all model checkpoints (or random weights if no checkpoint)."""
        def _cb(msg):
            if progress_callback:
                progress_callback(msg)
            print(f"[Pipeline] {msg}")

        _cb("Loading Module 1: Dual-Stream Classifier...")
        self._classifier = DualStreamClassifier(num_classes=config.CLASSIFIER_NUM_CLASSES)
        if config.CLASSIFIER_CKPT.exists():
            state = torch.load(config.CLASSIFIER_CKPT, map_location=self.device)
            self._classifier.load_state_dict(
                state.get("model_state_dict", state)
            )
            _cb("  ✓ Classifier checkpoint loaded")
        else:
            _cb("  ⚠ No checkpoint found — using random weights (demo mode)")
        self._classifier.to(self.device).eval()

        _cb("Loading Module 2: ELA U-Net...")
        self._unet = ELAUNet()
        if config.UNET_CKPT.exists():
            state = torch.load(config.UNET_CKPT, map_location=self.device)
            self._unet.load_state_dict(state.get("model_state_dict", state))
            _cb("  ✓ U-Net checkpoint loaded")
        else:
            _cb("  ⚠ No checkpoint found — using random weights (demo mode)")
        self._unet.to(self.device).eval()

        _cb("Loading Module 3: Fingerprint Encoder...")
        self._encoder = FingerprintEncoder(embed_dim=config.ENCODER_EMBED_DIM)
        if config.ENCODER_CKPT.exists():
            state = torch.load(config.ENCODER_CKPT, map_location=self.device)
            self._encoder.load_state_dict(state.get("model_state_dict", state))
            _cb("  ✓ Encoder checkpoint loaded")
        else:
            _cb("  ⚠ No checkpoint found — using random weights (demo mode)")
        self._encoder.to(self.device).eval()

        # Try to load embedding bank for k-NN
        bank_path   = config.OUTPUTS_DIR / "embedding_bank.npy"
        labels_path = config.OUTPUTS_DIR / "embedding_labels.npy"
        if bank_path.exists() and labels_path.exists():
            self._embedding_bank   = np.load(bank_path)
            raw_labels             = np.load(labels_path)
            self._embedding_labels = [config.GENERATOR_CLASSES[i] for i in raw_labels]
            _cb(f"  ✓ Embedding bank loaded: {len(self._embedding_labels)} samples")

        _cb("Loading Module 4: Temporal LSTM...")
        self._temporal = TemporalLSTM(feature_dim=TemporalLSTM.FEATURE_DIM)
        if config.TEMPORAL_CKPT.exists():
            state = torch.load(config.TEMPORAL_CKPT, map_location=self.device)
            self._temporal.load_state_dict(state.get("model_state_dict", state))
            _cb("  ✓ LSTM checkpoint loaded")
        else:
            _cb("  ⚠ No checkpoint found — using random weights (demo mode)")
        self._temporal.to(self.device).eval()

        _cb("All models ready.")

    def analyze_image(self, image_path: str, analysis_id: str = None) -> dict:
        """
        Run the full pipeline on a single image.

        Returns:
            Complete analysis dict suitable for JSON API response.
        """
        if analysis_id is None:
            analysis_id = str(uuid.uuid4())[:8]

        t_start = time.time()
        result  = {"analysis_id": analysis_id, "file_path": image_path, "is_video": False}

        img = Image.open(image_path).convert("RGB")

        # ── Module 1: Classification ────────────────────────────────────
        pixel_transform = transforms.Compose([
            transforms.Resize((config.CLASSIFIER_IMAGE_SIZE, config.CLASSIFIER_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ])
        pixel_t = pixel_transform(img).unsqueeze(0).to(self.device)
        fft_t   = compute_fft_features(img, size=config.CLASSIFIER_IMAGE_SIZE).unsqueeze(0).to(self.device)

        with torch.no_grad():
            cls_out = self._classifier(pixel_t, fft_t)
            probs   = F.softmax(cls_out["logits"], dim=-1).squeeze(0)

        cls_idx  = int(probs.argmax().item())
        result["classifier"] = {
            "label":      config.CLASS_NAMES[cls_idx],
            "class_idx":  cls_idx,
            "confidence": float(probs[cls_idx].item()),
            "probabilities": {
                name: float(probs[i].item())
                for i, name in enumerate(config.CLASS_NAMES)
            },
            "embedding": cls_out["embeddings"].squeeze(0).cpu().numpy().tolist(),
        }

        # ── Module 2: Localization ──────────────────────────────────────
        try:
            ela_img  = compute_ela(img, quality=config.ELA_QUALITY, amplify=config.ELA_AMPLIFY)
            img_r    = img.resize((config.UNET_IMAGE_SIZE, config.UNET_IMAGE_SIZE))
            ela_r    = ela_img.resize((config.UNET_IMAGE_SIZE, config.UNET_IMAGE_SIZE))

            norm = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ])
            rgb_t = norm(img_r)
            ela_t = norm(ela_r)
            x6    = torch.cat([rgb_t, ela_t], dim=0).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self._unet(x6)
                mask_p = torch.sigmoid(logits).squeeze().cpu().numpy()

            mask_binary    = (mask_p > 0.5).astype(np.uint8)
            tampered_ratio = float(mask_binary.mean())
            loc_conf       = float(mask_p[mask_binary == 1].mean()) if mask_binary.any() else 0.0

            from utils.heatmap_overlay import mask_to_overlay_b64
            overlay_b64 = mask_to_overlay_b64(img_r, mask_p, colormap="Reds", alpha=0.55)

            result["localization"] = {
                "mask_array":     mask_binary.tolist(),
                "tampered_ratio": tampered_ratio,
                "confidence":     loc_conf,
                "overlay_b64":    overlay_b64,
            }
        except Exception as e:
            result["localization"] = {"error": str(e), "tampered_ratio": 0.0, "confidence": 0.0, "overlay_b64": ""}

        # ── Module 3: Attribution ───────────────────────────────────────
        try:
            enc_transform = transforms.Compose([
                transforms.Resize((config.ENCODER_IMAGE_SIZE, config.ENCODER_IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ])
            enc_t = enc_transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                enc_out   = self._encoder(enc_t)
                embedding = enc_out["projection"].squeeze(0).cpu().numpy()
                class_log = enc_out["class_logits"].squeeze(0).cpu()
                cls_probs  = torch.softmax(class_log, dim=0).numpy()

            best_idx = int(cls_probs.argmax())

            from utils.tsne_plot import compute_tsne_position
            tsne_info = compute_tsne_position(
                embedding,
                reference_embeddings=self._embedding_bank,
                reference_labels=self._embedding_labels,
            )

            result["attribution"] = {
                "embedding":    embedding.tolist(),
                "attributed_to": config.GENERATOR_CLASSES[best_idx],
                "confidence":   float(cls_probs[best_idx]),
                "class_probs":  {c: float(cls_probs[i]) for i, c in enumerate(config.GENERATOR_CLASSES)},
                "tsne_info":    tsne_info,
            }
        except Exception as e:
            result["attribution"] = {"error": str(e), "attributed_to": "Unknown", "confidence": 0.5, "class_probs": {}}

        # ── Module 5a: Grad-CAM++ ───────────────────────────────────────
        try:
            gradcam = compute_gradcam_overlay(
                model=self._classifier,
                image_path=image_path,
                class_idx=cls_idx,
                device=self.device,
            )
            result["gradcam"] = gradcam
        except Exception as e:
            result["gradcam"] = {"error": str(e), "overlay_b64": ""}

        # ── Module 5b: EXIF ─────────────────────────────────────────────
        try:
            result["exif"] = analyze_anomalies(image_path)
        except Exception as e:
            result["exif"] = {"error": str(e), "anomalies": [], "exif_score": 0}

        # ── Score Fusion ─────────────────────────────────────────────────
        result["fusion"] = compute_authenticity_score(
            classifier_result=result.get("classifier"),
            localization_result=result.get("localization"),
            attribution_result=result.get("attribution"),
            exif_result=result.get("exif"),
            is_video=False,
        )

        # ── HTML Report ──────────────────────────────────────────────────
        html = generate_html_report(
            analysis_id=analysis_id,
            image_path=image_path,
            fusion_result=result["fusion"],
            classifier_result=result.get("classifier"),
            localization_result=result.get("localization"),
            attribution_result=result.get("attribution"),
            exif_result=result.get("exif"),
            gradcam_result=result.get("gradcam"),
            is_video=False,
        )
        report_path = config.OUTPUTS_DIR / f"report_{analysis_id}.html"
        save_report(html, str(report_path))
        result["report_path"] = str(report_path)
        result["report_url"]  = f"/report/{analysis_id}"

        result["elapsed_s"] = round(time.time() - t_start, 2)
        return result

    def analyze_video(self, video_path: str, analysis_id: str = None) -> dict:
        """Run the full pipeline on a video file."""
        if analysis_id is None:
            analysis_id = str(uuid.uuid4())[:8]

        t_start = time.time()
        result  = {"analysis_id": analysis_id, "file_path": video_path, "is_video": True}

        from video.video_pipeline import run_video_pipeline
        temporal = run_video_pipeline(
            video_path,
            classifier_checkpoint=str(config.CLASSIFIER_CKPT),
            temporal_checkpoint=str(config.TEMPORAL_CKPT),
            device=self.device,
        )
        result["temporal"] = temporal

        # Thumbnail EXIF (treat first frame as image if possible)
        try:
            from video.frame_extractor import get_video_thumbnail
            import tempfile, os
            thumb = get_video_thumbnail(video_path)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                thumb.save(f.name)
                result["exif"] = analyze_anomalies(f.name)
                os.unlink(f.name)
        except Exception:
            result["exif"] = {"anomalies": [], "exif_score": 0}

        result["fusion"] = compute_authenticity_score(
            temporal_result=temporal,
            exif_result=result.get("exif"),
            is_video=True,
        )

        html = generate_html_report(
            analysis_id=analysis_id,
            image_path=video_path,
            fusion_result=result["fusion"],
            temporal_result=temporal,
            exif_result=result.get("exif"),
            is_video=True,
        )
        report_path = config.OUTPUTS_DIR / f"report_{analysis_id}.html"
        save_report(html, str(report_path))
        result["report_path"] = str(report_path)
        result["report_url"]  = f"/report/{analysis_id}"
        result["elapsed_s"]   = round(time.time() - t_start, 2)
        return result


# Global singleton pipeline instance
_pipeline: Optional[DeepProvenancePipeline] = None


def get_pipeline() -> DeepProvenancePipeline:
    """Get or create the global pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = DeepProvenancePipeline()
        _pipeline.load_models()
    return _pipeline


if __name__ == "__main__":
    p = DeepProvenancePipeline()
    p.load_models()
    print("[Pipeline] All models loaded. Ready for inference.")
