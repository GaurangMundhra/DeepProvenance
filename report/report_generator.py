"""
report/report_generator.py
MODULE 5 — HTML Forensic Report Generator

Generates a self-contained HTML forensic report with all evidence embedded
as base64 images (no external dependencies, works offline).

The report includes:
  - Overall authenticity score with color gauge
  - Classification verdict and probabilities
  - Grad-CAM++ heatmap overlay
  - ELA heatmap overlay
  - Generator attribution with t-SNE plot
  - Video timeline chart (if applicable)
  - EXIF metadata table with anomaly highlights
  - Module explanations
"""

import sys
import json
import uuid
import datetime
from pathlib import Path
from typing import Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


REPORT_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Space Mono', 'JetBrains Mono', monospace;
    background: #0a0a0f;
    color: #e0e0e0;
    line-height: 1.6;
}
.container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
header {
    border-bottom: 1px solid #00f5ff30;
    padding-bottom: 1.5rem;
    margin-bottom: 2rem;
}
.logo { color: #00f5ff; font-size: 1.8rem; font-weight: 700; letter-spacing: 2px; }
.subtitle { color: #8e8e93; font-size: 0.85rem; margin-top: 0.3rem; }
.report-meta { color: #8e8e93; font-size: 0.8rem; margin-top: 0.5rem; }

.score-section {
    display: flex;
    align-items: center;
    gap: 3rem;
    padding: 2rem;
    background: #12121e;
    border: 1px solid #1e1e30;
    border-radius: 12px;
    margin-bottom: 2rem;
}
.score-gauge {
    display: flex;
    flex-direction: column;
    align-items: center;
    min-width: 160px;
}
.score-value {
    font-size: 4rem;
    font-weight: 700;
    line-height: 1;
}
.score-label { font-size: 0.75rem; color: #8e8e93; margin-top: 0.3rem; letter-spacing: 1px; }
.verdict-badge {
    display: inline-block;
    padding: 0.4rem 1.2rem;
    border-radius: 4px;
    font-size: 0.9rem;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 0.8rem;
}
.verdict-green  { background: #32d74b22; color: #32d74b; border: 1px solid #32d74b60; }
.verdict-orange { background: #ff9f0a22; color: #ff9f0a; border: 1px solid #ff9f0a60; }
.verdict-red    { background: #ff2d5522; color: #ff2d55; border: 1px solid #ff2d5560; }

.score-details { flex: 1; }
.reasoning-text { font-size: 0.85rem; color: #a0a0b0; margin-top: 0.5rem; }

.section {
    background: #12121e;
    border: 1px solid #1e1e30;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}
.section-title {
    font-size: 0.75rem;
    letter-spacing: 2px;
    color: #00f5ff;
    text-transform: uppercase;
    border-bottom: 1px solid #00f5ff20;
    padding-bottom: 0.8rem;
    margin-bottom: 1.2rem;
}

.image-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 1rem;
}
.image-card { text-align: center; }
.image-card img {
    width: 100%;
    border-radius: 8px;
    border: 1px solid #2c2c3e;
    display: block;
}
.image-caption {
    font-size: 0.75rem;
    color: #8e8e93;
    margin-top: 0.5rem;
    letter-spacing: 0.5px;
}

.prob-bar-wrap { margin: 0.5rem 0; }
.prob-label { display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 0.2rem; }
.prob-bar { height: 6px; border-radius: 3px; background: #1e1e30; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 3px; transition: width 0.3s; }
.bar-real     { background: #32d74b; }
.bar-ai       { background: #ff2d55; }
.bar-manip    { background: #ff9f0a; }

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}
th {
    text-align: left;
    color: #00f5ff;
    font-size: 0.72rem;
    letter-spacing: 1px;
    border-bottom: 1px solid #2c2c3e;
    padding: 0.6rem 0.8rem;
}
td {
    padding: 0.5rem 0.8rem;
    border-bottom: 1px solid #1a1a2e;
    color: #c0c0d0;
    word-break: break-word;
}
tr:last-child td { border-bottom: none; }
.anomaly-high   { color: #ff2d55; font-weight: 600; }
.anomaly-medium { color: #ff9f0a; }
.anomaly-low    { color: #ffd60a; }
.anomaly-none   { color: #32d74b; }

.component-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin-top: 0.5rem;
}
.component-card {
    background: #0d0d1a;
    border: 1px solid #2c2c3e;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.component-score { font-size: 2rem; font-weight: 700; }
.component-name  { font-size: 0.7rem; color: #8e8e93; letter-spacing: 1px; text-transform: uppercase; margin-top: 0.3rem; }

footer {
    border-top: 1px solid #1e1e30;
    padding-top: 1rem;
    margin-top: 2rem;
    font-size: 0.75rem;
    color: #505060;
    text-align: center;
}

@media print {
    body { background: white; color: black; }
    .section { border: 1px solid #ccc; }
}
"""


def _score_color(score: float) -> str:
    if score >= 61:
        return "#32d74b"
    elif score >= 31:
        return "#ff9f0a"
    else:
        return "#ff2d55"


def _verdict_class(verdict_color: str) -> str:
    return {
        "green":  "verdict-green",
        "orange": "verdict-orange",
        "red":    "verdict-red",
    }.get(verdict_color, "verdict-orange")


def generate_html_report(
    analysis_id: str,
    image_path: str,
    fusion_result: Dict,
    classifier_result: Optional[Dict] = None,
    localization_result: Optional[Dict] = None,
    attribution_result: Optional[Dict] = None,
    temporal_result: Optional[Dict] = None,
    exif_result: Optional[Dict] = None,
    gradcam_result: Optional[Dict] = None,
    is_video: bool = False,
) -> str:
    """
    Generate a complete self-contained HTML forensic report.

    Returns:
        HTML string of the full report
    """
    score   = fusion_result.get("authenticity_score", 50.0)
    verdict = fusion_result.get("verdict_label", "UNKNOWN")
    verdict_color = fusion_result.get("verdict_color", "orange")
    reasoning     = fusion_result.get("reasoning", "")
    components    = fusion_result.get("component_scores", {})
    timestamp     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    file_name     = Path(image_path).name if image_path else "Unknown"

    # ── Probability bars ────────────────────────────────────────────────────
    prob_bars = ""
    if classifier_result:
        probs = classifier_result.get("probabilities", {})
        for cls, bar_cls in [("REAL", "bar-real"), ("AI_GENERATED", "bar-ai"), ("MANIPULATED", "bar-manip")]:
            p = probs.get(cls, 0.0)
            prob_bars += f"""
            <div class="prob-bar-wrap">
                <div class="prob-label">
                    <span>{cls.replace("_", " ")}</span>
                    <span>{p*100:.1f}%</span>
                </div>
                <div class="prob-bar">
                    <div class="prob-fill {bar_cls}" style="width:{p*100:.1f}%"></div>
                </div>
            </div>"""

    # ── Image evidence ───────────────────────────────────────────────────────
    image_cards = ""

    if gradcam_result and gradcam_result.get("overlay_b64"):
        image_cards += f"""
        <div class="image-card">
            <img src="{gradcam_result['overlay_b64']}" alt="Grad-CAM++ Heatmap" />
            <div class="image-caption">GRAD-CAM++ — Classifier Focus Regions</div>
        </div>"""

    if localization_result and localization_result.get("overlay_b64"):
        image_cards += f"""
        <div class="image-card">
            <img src="{localization_result['overlay_b64']}" alt="ELA Heatmap" />
            <div class="image-caption">ELA HEATMAP — Manipulated Regions (red = tampered)</div>
        </div>"""

    if attribution_result:
        tsne_b64 = (attribution_result.get("tsne_info", {}) or {}).get("tsne_plot_b64", "")
        if tsne_b64:
            image_cards += f"""
            <div class="image-card">
                <img src="{tsne_b64}" alt="t-SNE Fingerprint Plot" />
                <div class="image-caption">t-SNE FINGERPRINT SPACE — Generator Attribution</div>
            </div>"""

    # ── Video section ────────────────────────────────────────────────────────
    video_section = ""
    if is_video and temporal_result:
        timeline_b64 = temporal_result.get("timeline_b64", "")
        verdict_v    = temporal_result.get("verdict", "UNKNOWN")
        fake_p       = temporal_result.get("fake_probability", 0.5)
        flagged      = temporal_result.get("flagged_timestamps", [])
        thumbnail    = temporal_result.get("thumbnail_b64", "")

        flagged_str = ", ".join(f"{t}s" for t in flagged) if flagged else "None"
        thumb_html  = f'<img src="{thumbnail}" alt="Video Thumbnail" style="max-width:200px;border-radius:8px;border:1px solid #2c2c3e;float:right;margin:0 0 1rem 1rem;" />' if thumbnail else ""

        video_section = f"""
        <div class="section">
            <div class="section-title">📹 Video Temporal Analysis</div>
            {thumb_html}
            <p style="font-size:0.85rem;color:#a0a0b0;margin-bottom:1rem;">
                Video Verdict: <strong style="color:{'#32d74b' if verdict_v=='REAL' else '#ff2d55'}">{verdict_v}</strong>
                &nbsp;|&nbsp; Fake Probability: <strong>{fake_p*100:.1f}%</strong>
                &nbsp;|&nbsp; Suspicious Timestamps: <span style="color:#ff2d55">{flagged_str}</span>
            </p>
            {"<img src='" + timeline_b64 + "' alt='Timeline Chart' style='width:100%;border-radius:8px;' />" if timeline_b64 else "<p style='color:#8e8e93;'>Timeline chart not available.</p>"}
        </div>"""

    # ── Attribution section ──────────────────────────────────────────────────
    attr_section = ""
    if attribution_result:
        attributed_to = attribution_result.get("attributed_to", "Unknown")
        attr_conf     = attribution_result.get("confidence", 0.0)
        class_probs   = attribution_result.get("class_probs", {})
        prob_rows = ""
        for gen, prob in sorted(class_probs.items(), key=lambda x: -x[1]):
            prob_rows += f"""
            <tr>
                <td>{gen}</td>
                <td>
                    <div style="display:flex;align-items:center;gap:0.5rem;">
                        <div style="flex:1;background:#1e1e30;border-radius:3px;height:6px;">
                            <div style="width:{prob*100:.0f}%;height:6px;background:#00f5ff;border-radius:3px;"></div>
                        </div>
                        <span>{prob*100:.1f}%</span>
                    </div>
                </td>
            </tr>"""
        attr_section = f"""
        <div class="section">
            <div class="section-title">🔍 Generator Attribution</div>
            <p style="margin-bottom:1rem;font-size:0.85rem;color:#a0a0b0;">
                Likely generated by: <strong style="color:#00f5ff">{attributed_to}</strong>
                &nbsp;({attr_conf*100:.0f}% confidence)
            </p>
            <table>
                <thead><tr><th>Generator</th><th>Confidence</th></tr></thead>
                <tbody>{prob_rows}</tbody>
            </table>
        </div>"""

    # ── EXIF section ─────────────────────────────────────────────────────────
    exif_section = ""
    if exif_result:
        anomalies  = exif_result.get("anomalies", [])
        exif_data  = exif_result.get("exif", {})
        exif_summary = exif_result.get("summary", "")
        gps        = exif_result.get("gps")

        anomaly_rows = ""
        for anom in anomalies:
            sev   = anom.get("severity", "LOW")
            cls   = {"HIGH": "anomaly-high", "MEDIUM": "anomaly-medium", "LOW": "anomaly-low"}.get(sev, "anomaly-low")
            anomaly_rows += f"""
            <tr>
                <td class="{cls}">{anom.get('field', '')}</td>
                <td class="{cls}">{sev}</td>
                <td>{anom.get('description', '')}</td>
                <td style="font-family:monospace;font-size:0.75rem;">{str(anom.get('value',''))[:60]}</td>
            </tr>"""

        if not anomaly_rows:
            anomaly_rows = '<tr><td colspan="4" class="anomaly-none">✓ No anomalies detected</td></tr>'

        exif_rows = ""
        for k, v in list(exif_data.items())[:20]:  # limit display
            exif_rows += f'<tr><td style="color:#8e8e93;">{k}</td><td>{str(v)[:100]}</td></tr>'

        gps_html = f'<p style="margin-top:0.8rem;font-size:0.8rem;color:#8e8e93;">📍 GPS: Lat {gps.get("latitude","?")}, Lon {gps.get("longitude","?")}</p>' if gps else ""

        exif_section = f"""
        <div class="section">
            <div class="section-title">📋 EXIF Metadata Analysis</div>
            <p style="font-size:0.82rem;color:#a0a0b0;margin-bottom:1rem;">{exif_summary}</p>
            {gps_html}
            <p style="font-size:0.75rem;color:#00f5ff;letter-spacing:1px;text-transform:uppercase;margin:1rem 0 0.5rem;">Anomalies</p>
            <table>
                <thead><tr><th>Field</th><th>Severity</th><th>Description</th><th>Value</th></tr></thead>
                <tbody>{anomaly_rows}</tbody>
            </table>
            <details style="margin-top:1rem;">
                <summary style="cursor:pointer;color:#8e8e93;font-size:0.8rem;">View raw EXIF data</summary>
                <table style="margin-top:0.5rem;">
                    <thead><tr><th>Tag</th><th>Value</th></tr></thead>
                    <tbody>{exif_rows}</tbody>
                </table>
            </details>
        </div>"""

    # ── Component score cards ─────────────────────────────────────────────────
    comp_cards = ""
    comp_labels = {
        "classifier":   "Classifier",
        "localization": "ELA Mask",
        "attribution":  "Attribution",
        "temporal":     "Temporal",
        "exif":         "EXIF",
    }
    for key, label in comp_labels.items():
        if key in components:
            s = components[key]
            color = _score_color(s)
            comp_cards += f"""
            <div class="component-card">
                <div class="component-score" style="color:{color}">{s:.0f}</div>
                <div class="component-name">{label}</div>
            </div>"""

    # ── Assemble HTML ────────────────────────────────────────────────────────
    score_color = _score_color(score)
    verdict_badge_cls = _verdict_class(verdict_color)
    verdict_display = verdict.replace("_", " ")
    classifier_label = (classifier_result or {}).get("label", "N/A")
    classifier_conf  = (classifier_result or {}).get("confidence", 0.0)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>DeepProvenance Forensic Report — {file_name}</title>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&display=swap" rel="stylesheet" />
    <style>
        {REPORT_CSS}
    </style>
</head>
<body>
<div class="container">
    <header>
        <div class="logo">⚡ DEEPPROVENANCE</div>
        <div class="subtitle">Media Authenticity & Synthetic Image Detection</div>
        <div class="report-meta">
            Report ID: {analysis_id} &nbsp;|&nbsp; File: {file_name} &nbsp;|&nbsp; Generated: {timestamp}
        </div>
    </header>

    <!-- Authenticity Score -->
    <div class="score-section">
        <div class="score-gauge">
            <div class="score-value" style="color:{score_color}">{score:.0f}</div>
            <div class="score-label">AUTHENTICITY SCORE / 100</div>
            <div class="verdict-badge {verdict_badge_cls}">{verdict_display}</div>
        </div>
        <div class="score-details">
            <p style="font-size:1rem;font-weight:600;margin-bottom:0.8rem;">
                Classification: <span style="color:{'#32d74b' if classifier_label=='REAL' else '#ff2d55'}">
                {classifier_label}</span> ({classifier_conf*100:.1f}% confidence)
            </p>
            {prob_bars}
            <p class="reasoning-text" style="margin-top:0.8rem;">{reasoning}</p>
        </div>
    </div>

    <!-- Component Scores -->
    <div class="section">
        <div class="section-title">📊 Module Component Scores</div>
        <div class="component-grid">
            {comp_cards}
        </div>
    </div>

    <!-- Visual Evidence -->
    <div class="section">
        <div class="section-title">🔬 Visual Forensic Evidence</div>
        <div class="image-grid">
            {image_cards if image_cards else '<p style="color:#8e8e93;">Visual evidence not available.</p>'}
        </div>
    </div>

    {video_section}
    {attr_section}
    {exif_section}

    <!-- Methodology -->
    <div class="section">
        <div class="section-title">⚙️ Analysis Methodology</div>
        <table>
            <thead><tr><th>Module</th><th>Technique</th><th>Purpose</th></tr></thead>
            <tbody>
                <tr><td>Module 1</td><td>Dual-Stream CNN + FFT Forensics</td><td>Pixel & frequency-domain classification</td></tr>
                <tr><td>Module 2</td><td>ELA + U-Net Segmentation</td><td>Pixel-level tampered region localization</td></tr>
                <tr><td>Module 3</td><td>SimCLR Contrastive Learning</td><td>Generator fingerprint attribution via k-NN</td></tr>
                <tr><td>Module 4</td><td>Bidirectional LSTM + Optical Flow</td><td>Temporal consistency analysis for video</td></tr>
                <tr><td>Module 5</td><td>Grad-CAM++ + EXIF Analysis</td><td>Explainability & metadata forensics</td></tr>
            </tbody>
        </table>
    </div>

    <footer>
        Generated by DeepProvenance v1.0 &nbsp;|&nbsp; 
        All analysis performed locally — no data transmitted externally &nbsp;|&nbsp;
        For research purposes only
    </footer>
</div>
</body>
</html>"""

    return html


def save_report(html: str, output_path: str):
    """Save HTML report to disk."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[ReportGenerator] Report saved to {output_path}")


if __name__ == "__main__":
    # Demo report
    from report.score_fusion import compute_authenticity_score
    fusion = compute_authenticity_score(
        classifier_result={
            "label": "AI_GENERATED", "confidence": 0.85,
            "probabilities": {"REAL": 0.10, "AI_GENERATED": 0.85, "MANIPULATED": 0.05}
        }
    )
    html = generate_html_report(
        analysis_id=str(uuid.uuid4())[:8],
        image_path="test.jpg",
        fusion_result=fusion,
        classifier_result={"label": "AI_GENERATED", "confidence": 0.85,
            "probabilities": {"REAL": 0.10, "AI_GENERATED": 0.85, "MANIPULATED": 0.05}},
    )
    out = config.OUTPUTS_DIR / "demo_report.html"
    save_report(html, str(out))
    print(f"[Demo] Report generated: {len(html)} characters")
