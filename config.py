"""
config.py — Central configuration for DeepProvenance.
All hyperparameters, paths, and ensemble weights are defined here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Ensure runtime directories exist
for _d in [CHECKPOINTS_DIR, UPLOADS_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Checkpoint Paths
# ─────────────────────────────────────────────
CLASSIFIER_CKPT   = CHECKPOINTS_DIR / "dual_stream_best.pth"
UNET_CKPT         = CHECKPOINTS_DIR / "ela_unet_best.pth"
ENCODER_CKPT      = CHECKPOINTS_DIR / "fingerprint_encoder_best.pth"
TEMPORAL_CKPT     = CHECKPOINTS_DIR / "temporal_lstm_best.pth"

# ─────────────────────────────────────────────
# Dataset Paths  (fill in after downloading)
# ─────────────────────────────────────────────
CIFAKE_DIR          = DATA_DIR / "cifake"
CASIA_DIR           = DATA_DIR / "casia_v2"
FAKE_FACES_DIR      = DATA_DIR / "140k_faces"
DIFFUSIONDB_DIR     = DATA_DIR / "diffusiondb"
FF_PLUS_DIR         = DATA_DIR / "faceforensics"

# ─────────────────────────────────────────────
# Module 1 — Dual-Stream Classifier
# ─────────────────────────────────────────────
CLASSIFIER_NUM_CLASSES  = 3        # REAL, AI_GENERATED, MANIPULATED
CLASSIFIER_BATCH_SIZE   = 32
CLASSIFIER_LR           = 1e-4
CLASSIFIER_EPOCHS       = 30
CLASSIFIER_IMAGE_SIZE   = 224
CLASSIFIER_EFFICIENTNET = "efficientnet_b4"   # timm model name
CLASSIFIER_FFT_SIZE     = 224                 # FFT output size
CLASSIFIER_EMBED_DIM    = 256                 # Fusion embedding dimension
CLASS_NAMES             = ["REAL", "AI_GENERATED", "MANIPULATED"]

# ─────────────────────────────────────────────
# Module 2 — ELA U-Net Localization
# ─────────────────────────────────────────────
UNET_BATCH_SIZE     = 8
UNET_LR             = 1e-4
UNET_EPOCHS         = 25
UNET_IMAGE_SIZE     = 512
UNET_ENCODER        = "resnet34"
ELA_QUALITY         = 90           # JPEG re-compression quality for ELA
ELA_AMPLIFY         = 10           # ELA difference amplification factor

# ─────────────────────────────────────────────
# Module 3 — Contrastive Fingerprint Encoder
# ─────────────────────────────────────────────
ENCODER_BATCH_SIZE      = 64
ENCODER_LR              = 3e-4
ENCODER_EPOCHS          = 50
ENCODER_IMAGE_SIZE      = 224
ENCODER_EMBED_DIM       = 128      # Contrastive embedding dimension
ENCODER_TEMPERATURE     = 0.07     # NT-Xent temperature
ENCODER_KNN_K           = 5        # k for k-NN attribution
GENERATOR_CLASSES       = ["StyleGAN2", "StableDiffusion", "DALL-E", "REAL"]

# ─────────────────────────────────────────────
# Module 4 — Temporal LSTM Video Detector
# ─────────────────────────────────────────────
TEMPORAL_BATCH_SIZE     = 16
TEMPORAL_LR             = 1e-3
TEMPORAL_EPOCHS         = 20
TEMPORAL_SEQ_LEN        = 30       # Number of frames per video clip
TEMPORAL_HIDDEN_SIZE    = 128
TEMPORAL_NUM_LAYERS     = 2
VIDEO_FPS               = 1        # Frames per second to extract
VIDEO_MAX_FRAMES        = 60       # Maximum frames to process
VIDEO_MAX_SIZE_MB       = 50       # Max upload size in MB

# ─────────────────────────────────────────────
# Module 5 — Score Fusion Weights
# ─────────────────────────────────────────────
# Weights for Authenticity Score ensemble (must sum to 1.0)
FUSION_WEIGHTS = {
    "classifier":   0.35,   # Module 1 – primary binary signal
    "localization": 0.25,   # Module 2 – spatial evidence
    "attribution":  0.20,   # Module 3 – generative model signature
    "temporal":     0.20,   # Module 4 – for videos only
}

# ─────────────────────────────────────────────
# Flask Server
# ─────────────────────────────────────────────
FLASK_HOST          = "0.0.0.0"
FLASK_PORT          = 5000
FLASK_DEBUG         = False
MAX_IMAGE_SIZE_MB   = 10
MAX_VIDEO_SIZE_MB   = 50
ALLOWED_IMAGE_EXT   = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXT   = {".mp4", ".avi", ".mov"}

# ─────────────────────────────────────────────
# Inference Device
# ─────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# Grad-CAM++ Target Layer
# ─────────────────────────────────────────────
GRADCAM_TARGET_LAYER = "conv_head"   # EfficientNet-B4 final conv layer name

# ─────────────────────────────────────────────
# Normalization Constants (ImageNet)
# ─────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────
# Training Misc
# ─────────────────────────────────────────────
SEED            = 42
NUM_WORKERS     = 4
PIN_MEMORY      = True
MIXED_PRECISION = True   # Use torch.cuda.amp
