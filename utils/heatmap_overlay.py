"""
utils/heatmap_overlay.py
Heatmap overlay utilities for visualizing manipulation masks and attention maps.

Used by Module 2 (ELA U-Net mask) and Module 5 (Grad-CAM++ overlay).
Returns images as base64-encoded PNG strings for embedding in HTML reports.
"""

import base64
import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


def mask_to_overlay_b64(
    original_img: Image.Image,
    prob_map: np.ndarray,
    colormap: str = "Reds",
    alpha: float = 0.5,
    size: tuple = (512, 512),
) -> str:
    """
    Overlay a probability heatmap on the original image.

    Args:
        original_img — PIL Image (RGB)
        prob_map     — (H, W) float array with values in [0, 1]
        colormap     — matplotlib colormap name
        alpha        — transparency of the heatmap overlay
        size         — output image size

    Returns:
        base64-encoded PNG string (with data URI prefix for direct HTML use)
    """
    # Resize both to target size
    orig = original_img.resize(size, Image.BILINEAR)
    orig_arr = np.array(orig)

    # Resize prob map
    heat_img = Image.fromarray((prob_map * 255).astype(np.uint8))
    heat_resized = np.array(heat_img.resize(size, Image.BILINEAR)) / 255.0

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colored = cmap(heat_resized)[:, :, :3]           # (H, W, 3) float [0,1]
    colored_uint8 = (colored * 255).astype(np.uint8)

    # Blend with original
    overlay = (orig_arr * (1 - alpha) + colored_uint8 * alpha).astype(np.uint8)
    result_img = Image.fromarray(overlay)

    # Encode to base64
    return pil_to_b64(result_img)


def heatmap_to_b64(
    prob_map: np.ndarray,
    colormap: str = "jet",
    size: tuple = (256, 256),
) -> str:
    """
    Convert a raw probability / attention map to a colorized heatmap PNG (base64).

    Args:
        prob_map — (H, W) float array
        colormap — matplotlib colormap
        size     — output size

    Returns:
        base64-encoded PNG string
    """
    # Normalize to [0, 1]
    mn, mx = prob_map.min(), prob_map.max()
    if mx > mn:
        norm = (prob_map - mn) / (mx - mn)
    else:
        norm = np.zeros_like(prob_map)

    cmap = cm.get_cmap(colormap)
    colored = cmap(norm)[:, :, :3]
    img = Image.fromarray((colored * 255).astype(np.uint8))
    img = img.resize(size, Image.BILINEAR)
    return pil_to_b64(img)


def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    """
    Convert a PIL Image to a base64 data URI string.

    Returns:
        "data:image/png;base64,<data>"
    """
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    mime = "png" if fmt.upper() == "PNG" else "jpeg"
    return f"data:image/{mime};base64,{b64}"


def side_by_side_b64(
    img1: Image.Image,
    img2: Image.Image,
    labels: list = ("Original", "Heatmap"),
    size: tuple = (400, 300),
) -> str:
    """
    Create a side-by-side comparison image and return as base64.

    Args:
        img1, img2 — PIL Images
        labels     — caption labels for each image
        size       — individual image size

    Returns:
        base64 PNG of combined image
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#0a0a0f")
    for ax, img, label in zip(axes, [img1, img2], labels):
        ax.imshow(img.resize(size, Image.BILINEAR))
        ax.set_title(label, color="#00f5ff", fontsize=12, pad=8)
        ax.axis("off")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", bbox_inches="tight", facecolor="#0a0a0f")
    plt.close()
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def save_overlay(
    original_img: Image.Image,
    prob_map: np.ndarray,
    save_path: str,
    colormap: str = "Reds",
    alpha: float = 0.5,
):
    """Save overlay directly to disk (for training/evaluation pipelines)."""
    heat_img = Image.fromarray((prob_map * 255).astype(np.uint8))
    heat_resized = np.array(heat_img.resize(original_img.size, Image.BILINEAR)) / 255.0
    orig_arr = np.array(original_img)

    cmap = cm.get_cmap(colormap)
    colored = (cmap(heat_resized)[:, :, :3] * 255).astype(np.uint8)
    overlay = (orig_arr * (1 - alpha) + colored * alpha).astype(np.uint8)
    Image.fromarray(overlay).save(save_path)
    print(f"[HeatmapOverlay] Saved to {save_path}")


if __name__ == "__main__":
    # Test heatmap overlay
    dummy_img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    dummy_mask = np.random.rand(256, 256)
    b64 = mask_to_overlay_b64(dummy_img, dummy_mask)
    print(f"[HeatmapOverlay] base64 prefix: {b64[:30]}...")
    print(f"[HeatmapOverlay] base64 length: {len(b64)} chars")
