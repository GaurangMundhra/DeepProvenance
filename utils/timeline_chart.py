"""
utils/timeline_chart.py
Per-frame authenticity timeline chart for Module 4 (Video Deepfake Detector).

Generates a dark-themed matplotlib chart showing:
  - Per-frame authenticity scores (line plot)
  - Suspicious regions highlighted in red
  - Attention weights as shaded area
  - Frame markers at detected manipulation timestamps
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def generate_timeline_chart(
    frame_scores: list,
    attn_weights: list = None,
    flagged_frames: list = None,
    fps: float = 1.0,
    verdict: str = "UNKNOWN",
    save_path: str = None,
    title: str = "Per-Frame Authenticity Timeline",
) -> str:
    """
    Generate a timeline chart of per-frame authenticity scores.

    Args:
        frame_scores   — list of float scores [0,1] (1.0 = likely real)
        attn_weights   — list of attention weights (optional, same length)
        flagged_frames — list of frame indices flagged as suspicious
        fps            — frames per second (to convert frame idx → seconds)
        verdict        — 'REAL' or 'FAKE' (affects chart color)
        save_path      — optional path to save PNG
        title          — chart title

    Returns:
        base64-encoded PNG data URI string
    """
    scores = np.array(frame_scores, dtype=np.float32)
    n = len(scores)
    times = np.arange(n) / fps  # time axis in seconds

    fig, ax = plt.subplots(figsize=(12, 5), facecolor="#0d0d1a")
    ax.set_facecolor("#0d0d1a")

    # ── Flagged region highlighting ────────────────────────────────────────
    if flagged_frames:
        for fi in flagged_frames:
            t = fi / fps
            ax.axvspan(t - 0.4 / fps, t + 0.4 / fps, alpha=0.25, color="#ff2d55", zorder=1)

    # ── Threshold lines ────────────────────────────────────────────────────
    ax.axhline(0.5, color="#ffd60a", lw=1.0, linestyle="--", alpha=0.6, label="Decision threshold (0.5)")
    ax.axhline(0.3, color="#ff2d55", lw=0.8, linestyle=":", alpha=0.5, label="High-risk zone (0.3)")

    # ── Attention weights as shaded area ────────────────────────────────
    if attn_weights is not None:
        attn = np.array(attn_weights, dtype=np.float32)
        attn = attn / (attn.max() + 1e-8)  # normalize to [0,1]
        ax.fill_between(
            times, 0, attn * 0.3,
            alpha=0.3, color="#00f5ff", label="Attention weight", zorder=2
        )

    # ── Main authenticity score line ───────────────────────────────────────
    line_color = "#32d74b" if verdict == "REAL" else "#ff2d55"
    ax.plot(times, scores, color=line_color, lw=2.0, zorder=5, label="Authenticity score")

    # ── Fill under the curve ───────────────────────────────────────────────
    ax.fill_between(times, 0, scores, alpha=0.15, color=line_color, zorder=3)

    # ── Scatter suspicious frames ──────────────────────────────────────────
    if flagged_frames:
        flagged_scores = [scores[min(fi, n-1)] for fi in flagged_frames]
        flagged_times  = [fi / fps for fi in flagged_frames]
        ax.scatter(
            flagged_times, flagged_scores,
            c="#ff2d55", s=80, zorder=6, marker="v",
            label=f"Suspicious frames ({len(flagged_frames)})",
        )

    # ── Styling ────────────────────────────────────────────────────────────
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time (seconds)", color="#8e8e93", fontsize=11)
    ax.set_ylabel("Authenticity Score", color="#8e8e93", fontsize=11)
    ax.tick_params(colors="#8e8e93", labelsize=9)
    ax.spines[:].set_color("#2c2c3e")
    ax.set_title(
        f"{title} — Verdict: {verdict}",
        color="#00f5ff",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    verdict_color = "#32d74b" if verdict == "REAL" else "#ff2d55"
    ax.text(
        0.98, 0.95, verdict,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=20, fontweight="bold",
        color=verdict_color, alpha=0.8,
    )

    legend = ax.legend(
        frameon=True, framealpha=0.2,
        facecolor="#1a1a2e", edgecolor="#2c2c3e",
        labelcolor="#e0e0e0", fontsize=9,
        loc="lower right",
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")

    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", dpi=120, bbox_inches="tight", facecolor="#0d0d1a")
    plt.close()
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def compute_flagged_frames(frame_scores: list, threshold: float = 0.4) -> list:
    """Return list of frame indices where score < threshold."""
    return [i for i, s in enumerate(frame_scores) if s < threshold]


if __name__ == "__main__":
    # Demo chart generation
    np.random.seed(42)
    n_frames = 60
    scores = np.clip(np.random.randn(n_frames) * 0.15 + 0.7, 0, 1).tolist()
    # Inject fake manipulation zone
    for i in range(20, 35):
        scores[i] = max(0.0, scores[i] - 0.5)

    flagged = compute_flagged_frames(scores)
    attn = np.random.rand(n_frames).tolist()

    b64 = generate_timeline_chart(
        frame_scores=scores,
        attn_weights=attn,
        flagged_frames=flagged,
        fps=1.0,
        verdict="FAKE",
    )
    print(f"[TimelineChart] Generated base64 PNG, length: {len(b64)} chars")
    print(f"[TimelineChart] Flagged frames: {flagged}")
