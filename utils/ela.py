"""
utils/ela.py
Error Level Analysis (ELA) preprocessing for Module 2.

ELA reveals regions in an image that were saved at different JPEG compression
levels. When an image is re-saved at a known quality level:
  - Authentic regions converge quickly → darker in the difference image
  - Manipulated/spliced regions retain higher error levels → brighter

Algorithm:
  1. Save image to in-memory buffer at reduced JPEG quality (e.g., 90)
  2. Subtract re-compressed image from original
  3. Amplify difference by 10x for visibility
  4. Return as PIL Image (or tensor)
"""

import io
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


def compute_ela(
    image_input,          # str (path) or PIL.Image
    quality: int = 90,
    amplify: int = 10,
    return_pil: bool = True,
):
    """
    Compute Error Level Analysis map for an image.

    Args:
        image_input — file path (str) or PIL Image
        quality     — JPEG re-compression quality [1, 95]
        amplify     — multiplication factor for difference amplification
        return_pil  — if True return PIL Image, else return numpy array

    Returns:
        PIL Image (RGB) or (H, W, 3) uint8 numpy array
        Bright regions indicate potential manipulation.
    """
    # Load image
    if isinstance(image_input, str):
        original = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        original = image_input.convert("RGB")
    else:
        raise TypeError(f"Expected str or PIL.Image, got {type(image_input)}")

    original_arr = np.array(original, dtype=np.float32)

    # Re-compress at target quality using in-memory buffer
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    recompressed_arr = np.array(recompressed, dtype=np.float32)

    # Absolute difference, amplified
    diff = np.abs(original_arr - recompressed_arr) * amplify

    # Clip to valid range
    ela_arr = np.clip(diff, 0, 255).astype(np.uint8)

    if return_pil:
        return Image.fromarray(ela_arr)
    return ela_arr


def ela_to_tensor(
    image_path: str,
    quality: int = 90,
    amplify: int = 10,
    size: int = 512,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Compute ELA and convert directly to a normalized tensor.

    Args:
        image_path — path to input image
        quality    — JPEG re-compression quality
        amplify    — amplification factor
        size       — spatial resize target
        normalize  — apply ImageNet normalization

    Returns:
        (3, size, size) float tensor
    """
    ela_img = compute_ela(image_path, quality=quality, amplify=amplify)
    ela_img = ela_img.resize((size, size), Image.BILINEAR)

    if normalize:
        from config import IMAGENET_MEAN, IMAGENET_STD
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        transform = transforms.ToTensor()

    return transform(ela_img)


def ela_batch_generator(image_paths: list, quality: int = 90, amplify: int = 10):
    """Generator that yields (original_arr, ela_arr) pairs for a list of paths."""
    for path in image_paths:
        original = np.array(Image.open(path).convert("RGB"))
        ela_arr  = compute_ela(path, quality=quality, amplify=amplify, return_pil=False)
        yield original, ela_arr


def save_ela_visualization(image_path: str, save_path: str, quality: int = 90, amplify: int = 10):
    """
    Save a side-by-side comparison: original | ELA map.

    Args:
        image_path — source image path
        save_path  — output PNG path
        quality    — ELA quality
        amplify    — amplification factor
    """
    import matplotlib.pyplot as plt

    original = Image.open(image_path).convert("RGB")
    ela_img  = compute_ela(image_path, quality=quality, amplify=amplify)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(ela_img)
    axes[1].set_title(f"ELA Map (quality={quality}, amplify={amplify}x)", fontsize=14)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[ELA] Visualization saved to {save_path}")


if __name__ == "__main__":
    import numpy as np

    # Synthetic test
    dummy_arr = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)
    dummy_img = Image.fromarray(dummy_arr)
    ela = compute_ela(dummy_img, quality=90, amplify=10)
    print(f"[ELA] output size: {ela.size}, mode: {ela.mode}")

    arr = compute_ela(dummy_img, quality=90, amplify=10, return_pil=False)
    print(f"[ELA] numpy array shape: {arr.shape}, dtype: {arr.dtype}")
    print(f"[ELA] value range: [{arr.min()}, {arr.max()}]")
