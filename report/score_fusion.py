"""
report/score_fusion.py
MODULE 5 — Multi-Evidence Authenticity Score Fusion

Combines outputs from all 4 detection modules into a single
0-100 Authenticity Score (higher = more likely real).

Weights are configurable in config.py. For video, all 4 modules contribute.
For images, Module 4 (temporal) is skipped and weights are renormalized.
"""

import sys
import numpy as np
from pathlib import Path
from typing import Optional, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def compute_authenticity_score(
    classifier_result: Optional[Dict] = None,
    localization_result: Optional[Dict] = None,
    attribution_result: Optional[Dict] = None,
    temporal_result: Optional[Dict] = None,
    exif_result: Optional[Dict] = None,
    is_video: bool = False,
) -> Dict:
    """
    Fuse outputs from all modules into a single Authenticity Score.

    Args:
        classifier_result   — Module 1 output dict (has 'probabilities' key)
        localization_result — Module 2 output dict (has 'tampered_ratio', 'confidence')
        attribution_result  — Module 3 output dict (has 'attributed_to', 'confidence')
        temporal_result     — Module 4 output dict (has 'fake_probability')
        exif_result         — Module 5 EXIF output (has 'exif_score')
        is_video            — Whether the input is a video

    Returns:
        dict with:
            authenticity_score  — 0–100 (100 = definitely real)
            verdict_label       — 'LIKELY_AUTHENTIC' | 'SUSPICIOUS' | 'LIKELY_FAKE'
            verdict_color       — 'green' | 'orange' | 'red'
            component_scores    — per-module sub-scores
            weights_used        — effective weights after renormalization
            confidence          — overall confidence of the assessment
            reasoning           — human-readable explanation
    """
    component_scores = {}
    weights          = {}

    # ── Module 1: Classifier ────────────────────────────────────────────
    if classifier_result is not None:
        probs = classifier_result.get("probabilities", {})
        real_prob = probs.get("REAL", 1.0 - classifier_result.get("confidence", 0.5)
                              if classifier_result.get("label") != "REAL" else classifier_result.get("confidence", 0.5))
        # real_prob in [0,1] → scale to [0,100]
        component_scores["classifier"] = float(real_prob) * 100.0
        weights["classifier"] = config.FUSION_WEIGHTS["classifier"]
    else:
        # No classifier result — use neutral 50
        component_scores["classifier"] = 50.0
        weights["classifier"] = 0.0  # don't count missing module

    # ── Module 2: Localization ─────────────────────────────────────────
    if localization_result is not None:
        tampered_ratio = float(localization_result.get("tampered_ratio", 0.0))
        localization_confidence = float(localization_result.get("confidence", 0.5))
        # If many pixels flagged as tampered → low authenticity
        loc_score = (1.0 - tampered_ratio) * 100.0
        component_scores["localization"] = loc_score
        weights["localization"] = config.FUSION_WEIGHTS["localization"]
    else:
        component_scores["localization"] = 50.0
        weights["localization"] = 0.0

    # ── Module 3: Attribution ──────────────────────────────────────────
    if attribution_result is not None:
        attributed_to = attribution_result.get("attributed_to", "UNKNOWN")
        attr_conf     = float(attribution_result.get("confidence", 0.5))
        # If attributed to REAL → high score, else low
        if attributed_to == "REAL":
            attr_score = 80.0 + attr_conf * 20.0    # 80–100
        else:
            attr_score = (1.0 - attr_conf) * 40.0    # 0–40
        component_scores["attribution"] = attr_score
        weights["attribution"] = config.FUSION_WEIGHTS["attribution"]
    else:
        component_scores["attribution"] = 50.0
        weights["attribution"] = 0.0

    # ── Module 4: Temporal ─────────────────────────────────────────────
    if temporal_result is not None and is_video:
        fake_prob = float(temporal_result.get("fake_probability", 0.5))
        temporal_score = (1.0 - fake_prob) * 100.0
        component_scores["temporal"] = temporal_score
        weights["temporal"] = config.FUSION_WEIGHTS["temporal"]
    else:
        component_scores["temporal"] = 50.0
        weights["temporal"] = 0.0  # skip for images

    # ── EXIF Bonus/Penalty ─────────────────────────────────────────────
    exif_adjustment = 0.0
    if exif_result is not None:
        exif_score = float(exif_result.get("exif_score", 0.0))
        # exif_score 0=clean, 100=suspicious → maps to -20..+5 adjustment
        exif_adjustment = 5.0 - (exif_score / 100.0) * 25.0
        component_scores["exif"] = max(0.0, 100.0 - exif_score)

    # ── Weighted Fusion ────────────────────────────────────────────────
    total_weight = sum(weights.values())
    if total_weight < 1e-6:
        # Fallback if all modules missing
        authenticity = 50.0
    else:
        # Renormalize weights
        norm_weights = {k: v / total_weight for k, v in weights.items()}
        authenticity = sum(
            norm_weights[k] * component_scores[k]
            for k in norm_weights
        )
        # Apply EXIF adjustment (capped)
        authenticity = np.clip(authenticity + exif_adjustment, 0.0, 100.0)

    authenticity = float(authenticity)

    # ── Verdict ────────────────────────────────────────────────────────
    if authenticity >= 61:
        verdict_label = "LIKELY_AUTHENTIC"
        verdict_color = "green"
        emoji = "✅"
    elif authenticity >= 31:
        verdict_label = "SUSPICIOUS"
        verdict_color = "orange"
        emoji = "⚠️"
    else:
        verdict_label = "LIKELY_FAKE"
        verdict_color = "red"
        emoji = "🚨"

    # ── Confidence Estimation ──────────────────────────────────────────
    # Confidence is high when score is far from 50 (clear decision)
    confidence = min(1.0, abs(authenticity - 50.0) / 50.0 * 1.5)

    # ── Human-readable Reasoning ───────────────────────────────────────
    reasoning_parts = []

    if "classifier" in component_scores and weights.get("classifier", 0) > 0:
        s = component_scores["classifier"]
        reasoning_parts.append(
            f"Frequency/pixel analysis: {s:.0f}/100 "
            f"({'authentic signal' if s > 60 else 'synthetic artifacts detected'})"
        )

    if "localization" in component_scores and weights.get("localization", 0) > 0:
        s = component_scores["localization"]
        tam = localization_result.get("tampered_ratio", 0.0) if localization_result else 0.0
        reasoning_parts.append(
            f"Tampered region: {tam*100:.1f}% of pixels flagged (localization score: {s:.0f}/100)"
        )

    if "attribution" in component_scores and weights.get("attribution", 0) > 0:
        s = component_scores["attribution"]
        attr = attribution_result.get("attributed_to", "UNKNOWN") if attribution_result else "UNKNOWN"
        conf = attribution_result.get("confidence", 0.0) if attribution_result else 0.0
        reasoning_parts.append(
            f"Generator attribution: '{attr}' ({conf*100:.0f}% confidence)"
        )

    if "temporal" in component_scores and weights.get("temporal", 0) > 0:
        s = component_scores["temporal"]
        reasoning_parts.append(f"Temporal consistency score: {s:.0f}/100")

    if exif_result:
        n_anom = exif_result.get("total_anomalies", 0)
        reasoning_parts.append(
            f"EXIF analysis: {n_anom} anomaly(s) found (adjustment: {exif_adjustment:+.1f} pts)"
        )

    reasoning = " | ".join(reasoning_parts) if reasoning_parts else "No analysis data available."

    return {
        "authenticity_score":  round(authenticity, 1),
        "verdict_label":       verdict_label,
        "verdict_color":       verdict_color,
        "verdict_emoji":       emoji,
        "component_scores":    {k: round(v, 1) for k, v in component_scores.items()},
        "weights_used":        {k: round(v, 3) for k, v in weights.items()},
        "exif_adjustment":     round(exif_adjustment, 1),
        "confidence":          round(confidence, 3),
        "reasoning":           reasoning,
        "is_video":            is_video,
    }


if __name__ == "__main__":
    # Demo fusion
    result = compute_authenticity_score(
        classifier_result={
            "label": "AI_GENERATED",
            "confidence": 0.87,
            "probabilities": {"REAL": 0.08, "AI_GENERATED": 0.87, "MANIPULATED": 0.05},
        },
        localization_result={
            "tampered_ratio": 0.35,
            "confidence": 0.72,
        },
        attribution_result={
            "attributed_to": "StableDiffusion",
            "confidence": 0.78,
        },
        temporal_result=None,
        exif_result={
            "exif_score": 45,
            "total_anomalies": 3,
        },
        is_video=False,
    )
    print("Authenticity Score:", result["authenticity_score"])
    print("Verdict:", result["verdict_label"], result["verdict_emoji"])
    print("Reasoning:", result["reasoning"])
    print("Components:", result["component_scores"])
