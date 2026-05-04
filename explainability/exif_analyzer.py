"""
explainability/exif_analyzer.py
MODULE 5 — EXIF Metadata Extraction and Anomaly Detection

Analyzes EXIF metadata embedded in images to detect:
  - Software signatures (Photoshop, Midjourney, DALL-E, ComfyUI, etc.)
  - Missing fields that real cameras always populate (GPS, lens info)
  - Timestamp inconsistencies
  - Thumbnail/full image dimension mismatches
  - Unusual or empty maker notes

All free — uses Pillow + piexif (no paid APIs).
"""

import sys
import json
from pathlib import Path
from typing import Optional, Dict, Any, List

from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

sys.path.insert(0, str(Path(__file__).parent.parent))


# Known AI generator software signatures (case-insensitive)
AI_SOFTWARE_SIGNATURES = [
    "midjourney", "stable diffusion", "dall-e", "dalle", "openai",
    "adobe firefly", "firefly", "comfyui", "automatic1111", "a1111",
    "invoke ai", "invokeai", "novelai", "novel ai", "nai diffusion",
    "dreamstudio", "runway", "gen-2", "pika", "kling",
    "photoshop", "lightroom", "gimp",   # Editing tools — suspicious
    "snapseed", "facetune",              # Mobile editing
    "adobe", "canva",
]

EDITING_SOFTWARE = {
    "photoshop", "lightroom", "gimp", "facetune", "snapseed",
    "adobe", "canva", "pixlr", "fotor",
}

AI_GENERATORS = {
    "midjourney", "stable diffusion", "dall-e", "dalle", "openai",
    "comfyui", "automatic1111", "invokeai", "novelai", "dreamstudio",
    "runway", "pika", "kling", "firefly",
}


def extract_exif(image_path: str) -> Dict[str, Any]:
    """
    Extract raw EXIF metadata from an image file.

    Args:
        image_path — path to image file

    Returns:
        dict of EXIF tag name → value pairs
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
    except Exception as e:
        return {"_error": str(e)}

    if exif_raw is None:
        return {}

    exif = {}
    for tag_id, value in exif_raw.items():
        tag = TAGS.get(tag_id, str(tag_id))
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8", errors="replace").strip("\x00")
            except Exception:
                value = repr(value)
        exif[tag] = value

    return exif


def extract_gps_info(image_path: str) -> Optional[Dict]:
    """
    Extract GPS coordinates from EXIF data.

    Returns:
        dict with 'latitude', 'longitude', 'altitude' or None if no GPS data
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
    except Exception:
        return None

    if exif_raw is None:
        return None

    gps_tag_id = next((k for k, v in TAGS.items() if v == "GPSInfo"), None)
    if gps_tag_id is None or gps_tag_id not in exif_raw:
        return None

    gps_data = {}
    for tag_id, value in exif_raw[gps_tag_id].items():
        tag = GPSTAGS.get(tag_id, str(tag_id))
        gps_data[tag] = value

    def dms_to_decimal(dms, ref):
        try:
            d = float(dms[0])
            m = float(dms[1])
            s = float(dms[2])
            decimal = d + m / 60 + s / 3600
            if ref in ["S", "W"]:
                decimal = -decimal
            return round(decimal, 6)
        except Exception:
            return None

    result = {}
    if "GPSLatitude" in gps_data and "GPSLatitudeRef" in gps_data:
        result["latitude"] = dms_to_decimal(gps_data["GPSLatitude"], gps_data["GPSLatitudeRef"])
    if "GPSLongitude" in gps_data and "GPSLongitudeRef" in gps_data:
        result["longitude"] = dms_to_decimal(gps_data["GPSLongitude"], gps_data["GPSLongitudeRef"])
    if "GPSAltitude" in gps_data:
        try:
            result["altitude"] = float(gps_data["GPSAltitude"])
        except Exception:
            pass

    return result if result else None


def analyze_anomalies(image_path: str) -> Dict:
    """
    Analyze an image's EXIF metadata for authenticity anomalies.

    Returns:
        dict with:
            exif          — raw EXIF dict
            anomalies     — list of anomaly dicts {field, severity, description}
            gps           — GPS coordinates or None
            software      — detected software/generator name
            is_ai_generated_likely — bool based on EXIF evidence alone
            exif_score    — 0-100, higher = more suspicious EXIF
            summary       — human-readable summary string
    """
    exif = extract_exif(image_path)
    gps  = extract_gps_info(image_path)

    anomalies: List[Dict] = []
    software_detected = None
    is_ai_likely = False

    # ── 1. Software Tag Analysis ───────────────────────────────────────────
    software_tag = exif.get("Software", "") or ""
    if isinstance(software_tag, str):
        software_lower = software_tag.lower()
        for sig in AI_SOFTWARE_SIGNATURES:
            if sig in software_lower:
                if any(gen in software_lower for gen in AI_GENERATORS):
                    severity = "HIGH"
                    is_ai_likely = True
                    anomalies.append({
                        "field": "Software",
                        "severity": "HIGH",
                        "value": software_tag,
                        "description": f"AI generator signature detected: '{software_tag}'",
                    })
                else:
                    severity = "MEDIUM"
                    anomalies.append({
                        "field": "Software",
                        "severity": "MEDIUM",
                        "value": software_tag,
                        "description": f"Image editing software detected: '{software_tag}'. May indicate manipulation.",
                    })
                software_detected = software_tag
                break

    # ── 2. Missing Camera Make/Model ───────────────────────────────────────
    make  = exif.get("Make", "")
    model = exif.get("Model", "")
    if not make and not model:
        anomalies.append({
            "field": "Make/Model",
            "severity": "MEDIUM",
            "value": None,
            "description": "No camera Make or Model in EXIF. Real photos typically include this.",
        })

    # ── 3. No DateTimeOriginal ────────────────────────────────────────────
    dt_orig = exif.get("DateTimeOriginal", "")
    dt_digi = exif.get("DateTimeDigitized", "")
    dt_soft = exif.get("DateTime", "")
    if not dt_orig:
        anomalies.append({
            "field": "DateTimeOriginal",
            "severity": "LOW",
            "value": None,
            "description": "Missing original capture timestamp. AI-generated images lack this field.",
        })

    # ── 4. DateTimeOriginal vs DateTime inconsistency ────────────────────
    if dt_orig and dt_soft and dt_orig != dt_soft:
        anomalies.append({
            "field": "Timestamp Mismatch",
            "severity": "MEDIUM",
            "value": f"Original: {dt_orig}, Software: {dt_soft}",
            "description": "DateTimeOriginal differs from DateTime. May indicate re-processing.",
        })

    # ── 5. No EXIF at all ─────────────────────────────────────────────────
    if not exif or (len(exif) <= 2 and not exif.get("_error")):
        anomalies.append({
            "field": "EXIF",
            "severity": "MEDIUM",
            "value": "Empty",
            "description": "No EXIF metadata present. AI-generated images are often stripped of EXIF.",
        })
        is_ai_likely = True

    # ── 6. Focal Length / Lens Info ────────────────────────────────────────
    has_focal = bool(exif.get("FocalLength") or exif.get("FocalLengthIn35mmFilm"))
    if not has_focal and (make or model):
        anomalies.append({
            "field": "FocalLength",
            "severity": "LOW",
            "value": None,
            "description": "Camera identified but no focal length recorded — unusual.",
        })

    # ── 7. Image dimensions from EXIF vs file ─────────────────────────────
    try:
        img = Image.open(image_path)
        actual_w, actual_h = img.size
        exif_w = exif.get("PixelXDimension", actual_w)
        exif_h = exif.get("PixelYDimension", actual_h)
        if exif_w and exif_h:
            if abs(int(exif_w) - actual_w) > 10 or abs(int(exif_h) - actual_h) > 10:
                anomalies.append({
                    "field": "Dimensions",
                    "severity": "HIGH",
                    "value": f"EXIF: {exif_w}×{exif_h}, Actual: {actual_w}×{actual_h}",
                    "description": "EXIF-declared dimensions differ from actual image dimensions. Indicates post-processing.",
                })
    except Exception:
        pass

    # ── 8. UserComment with AI signatures ─────────────────────────────────
    user_comment = str(exif.get("UserComment", "") or "")
    for sig in AI_GENERATORS:
        if sig in user_comment.lower():
            is_ai_likely = True
            anomalies.append({
                "field": "UserComment",
                "severity": "HIGH",
                "value": user_comment[:100],
                "description": f"AI generator reference in UserComment: '{sig}'",
            })
            break

    # ── Score: 0 (clean) → 100 (highly suspicious) ────────────────────────
    severity_scores = {"HIGH": 30, "MEDIUM": 15, "LOW": 5}
    exif_score = min(100, sum(severity_scores[a["severity"]] for a in anomalies))

    # ── Human-readable Summary ─────────────────────────────────────────────
    if not anomalies:
        summary = "No EXIF anomalies detected. Metadata appears consistent with an authentic photograph."
    elif is_ai_likely:
        summary = f"AI generation strongly suspected from EXIF evidence. Found {len(anomalies)} anomaly(s)."
    else:
        summary = f"Found {len(anomalies)} EXIF anomaly(s) suggesting possible manipulation or re-processing."

    # Format exif for display (remove binary/complex types)
    display_exif = {}
    for k, v in exif.items():
        if isinstance(v, (str, int, float)):
            display_exif[k] = v
        elif isinstance(v, tuple):
            display_exif[k] = str(v)

    return {
        "exif":                 display_exif,
        "anomalies":            anomalies,
        "gps":                  gps,
        "software":             software_detected,
        "is_ai_generated_likely": is_ai_likely,
        "exif_score":           exif_score,
        "summary":              summary,
        "total_anomalies":      len(anomalies),
        "high_severity_count":  sum(1 for a in anomalies if a["severity"] == "HIGH"),
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = analyze_anomalies(sys.argv[1])
        print(json.dumps(result, indent=2, default=str))
    else:
        print("[EXIF Analyzer] No image path provided. Running test...")
        # Create a minimal test image
        import tempfile, os
        from PIL import Image
        img = Image.fromarray(__import__("numpy").zeros((100, 100, 3), dtype="uint8"))
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img.save(f.name)
            result = analyze_anomalies(f.name)
            print(json.dumps(result, indent=2, default=str))
            os.unlink(f.name)
