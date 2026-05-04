# DeepProvenance

**Deep Learning Platform for Media Authenticity and Synthetic Image Detection**

A production-ready, multi-module deep learning platform that detects AI-generated, manipulated, or authentic media using 5 independent forensic techniques — all running locally on your GPU.

---

## Team Members & Modules

| Member | Module | Technique |
|--------|--------|-----------|
| Member 1 | Dual-Stream CNN + FFT Forensics | EfficientNet-B4 + Frequency CNN + Attention Fusion |
| Member 2 | ELA U-Net Localization | 6-channel U-Net (RGB + ELA) with ResNet-34 |
| Member 3 | Contrastive Fingerprint Attribution | SimCLR NT-Xent + k-NN attribution |
| Member 4 | Temporal LSTM Video Detector | Bidirectional LSTM + Farneback Optical Flow |
| Member 5 | Explainability + Score Fusion | Grad-CAM++ + EXIF + Weighted Ensemble |

---

## System Requirements

- **GPU**: NVIDIA RTX 4060 8GB (or similar with ≥6GB VRAM)
- **RAM**: 16GB+
- **OS**: Windows 10/11 or Linux
- **Python**: 3.10+
- **CUDA**: 11.8+ (for PyTorch GPU support)

---

## Setup Instructions

### 1. Create Conda Environment

```bash
conda create -n deepprov python=3.10 -y
conda activate deepprov
```

### 2. Install PyTorch with CUDA

```bash
# For CUDA 11.8 (RTX 4060)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify GPU:
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. Install Project Dependencies

```bash
cd "c:\Users\rushi\Documents\DL Project\DeepProvenance"
pip install -r requirements.txt
```

---

## Dataset Download Instructions

### Module 1 — CIFAKE + CASIA v2.0

**CIFAKE** (Kaggle, 120k images):
```
1. Go to: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
2. Download and extract to: data/cifake/
3. Run: python data/prepare_classifier_data.py
```

**CASIA v2.0** (CASIA Tampering Detection Evaluation Database):
```
1. Request from: https://forensics.idealtest.org/
2. Extract to: data/casia_v2/
   Structure: data/casia_v2/Au/, data/casia_v2/Tp/, data/casia_v2/mask/
```

### Module 3 — 140k Real/Fake Faces + DiffusionDB

**140k Real and Fake Faces** (Kaggle):
```
1. https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
2. Extract to: data/140k_faces/
3. Run: python data/prepare_fingerprint_data.py
```

**DiffusionDB subset** (HuggingFace, free):
```python
from datasets import load_dataset
ds = load_dataset("poloclub/diffusiondb", "2m_first_1k", split="train")
# Save images to: data/diffusiondb/
```

### Module 4 — FaceForensics++

```
1. Request access (free for academic): https://github.com/ondyari/FaceForensics
2. Download c40 (compressed) version
3. Extract to: data/faceforensics/
4. Run: python data/extract_video_features.py
```

---

## Training Commands

```bash
# Module 1 — Dual-Stream Classifier (~30 epochs, ~2h on RTX 4060)
python train/train_classifier.py

# Module 2 — ELA U-Net (~25 epochs, ~3h on RTX 4060)
python train/train_localization.py

# Module 3 — Contrastive Encoder (~50 epochs, ~4h on RTX 4060)
python train/train_contrastive.py

# Module 4 — Temporal LSTM (~20 epochs, ~30min after feature extraction)
python train/train_temporal.py
```

---

## Evaluation Commands

```bash
python evaluate/eval_classifier.py    # Accuracy, F1, ROC-AUC, confusion matrix
python evaluate/eval_localization.py  # IoU, pixel F1, precision, recall
python evaluate/eval_attribution.py  # k-NN accuracy, t-SNE plot
```

---

## Running the Demo (No Trained Checkpoints Needed)

```bash
# Tests full pipeline with random weights (structural validation)
python demo.py

# With a real image
python demo.py --image path/to/image.jpg

# With a real video
python demo.py --video path/to/video.mp4
```

---

## Running the Web App

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

- Upload an image (JPG/PNG/WEBP, max 10MB) or video (MP4/AVI/MOV, max 50MB)
- Watch real-time progress via SSE
- View results dashboard with gauge, heatmaps, attribution, timeline
- Download full forensic HTML report

---

## Project Structure

```
DeepProvenance/
├── app.py                          # Flask web application
├── config.py                       # Centralized hyperparameters
├── demo.py                         # End-to-end demo (random weights)
├── requirements.txt
│
├── models/
│   ├── dual_stream_classifier.py   # Module 1: EfficientNet-B4 + FFT CNN
│   ├── ela_unet.py                 # Module 2: 6-channel U-Net
│   ├── fingerprint_encoder.py      # Module 3: ResNet-50 + SimCLR
│   └── temporal_lstm.py            # Module 4: Bidirectional LSTM
│
├── train/                          # Training scripts (one per module)
├── evaluate/                       # Evaluation scripts
├── utils/                          # FFT, ELA, heatmap, t-SNE, timeline
├── video/                          # Frame extraction, optical flow, pipeline
├── explainability/                 # Grad-CAM++, EXIF analyzer
├── report/                         # Score fusion, HTML report generator
├── pipeline/                       # Full end-to-end orchestrator
│
├── static/css/style.css            # Cyberpunk dark theme
├── static/js/main.js               # Upload page logic
├── static/js/results.js            # Results dashboard
├── templates/                      # HTML templates (index, analyzing, results, about)
│
├── checkpoints/                    # Saved model weights (git-ignored)
├── data/                           # Datasets (git-ignored)
├── uploads/                        # User uploads (git-ignored)
└── outputs/                        # Reports, plots, embeddings (git-ignored)
```

---

## What Makes This Unique

> When the professor asks "what unique technique have you used?" — say this:

1. **Dual-stream frequency forensics** — We explicitly analyze the FFT frequency spectrum because AI generators leave periodic artifacts invisible to humans but detectable in frequency domain. Most projects only use pixel-space CNNs.

2. **Contrastive fingerprint attribution** — We go beyond binary real/fake detection to attribute *which* generative model created the image using SimCLR-style contrastive embeddings, not just a classifier. This is genuinely novel at course-project level.

3. **Temporal optical flow consistency** — For videos, we model temporal inconsistencies in optical flow as a forgery signal — borrowed from video forensics research papers, not typical academic projects.

4. **6-channel ELA-fused segmentation** — We feed both the original image AND its Error Level Analysis map as a 6-channel U-Net input, enabling pixel-level localization that standard classifiers cannot achieve.

5. **Multi-evidence score fusion** — Final authenticity score is a weighted ensemble of 4 independent forensic signals — not a single model output. Like a panel of forensic experts voting.

---

## Target Performance

| Module | Metric | Target |
|--------|--------|--------|
| Classifier | Accuracy | >90% |
| U-Net | Mean IoU | >0.60 |
| Encoder | k-NN Attribution Accuracy | >80% |
| Temporal LSTM | Video Accuracy | >85% |
| Inference Time | Per image (RTX 4060) | <30s |

---

## Screenshots

*(Add screenshots after running the web app)*

- `screenshots/upload_page.png`
- `screenshots/analyzing_page.png`
- `screenshots/results_dashboard.png`
- `screenshots/forensic_report.png`

---

## License

MIT License — Free for academic use. No paid APIs or services required.
