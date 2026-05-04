"""
utils/fft_transform.py
FFT (Fast Fourier Transform) preprocessing for Module 1 Stream B.

AI generators leave detectable periodic artifacts in frequency domain:
  - GAN upsampling creates grid-like spectral peaks
  - Diffusion model denoising introduces high-frequency patterns
  - Real photographs follow natural 1/f^α power spectrum

This module computes the log-magnitude FFT spectrum for each RGB channel
and returns it as a normalized tensor suitable for the FrequencyCNN.
"""

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def compute_fft_features(
    img: Image.Image,
    size: int = 224,
    log_scale: bool = True,
    center_shift: bool = True,
) -> torch.Tensor:
    """
    Compute the FFT magnitude spectrum for each channel of an RGB image.

    Args:
        img          — PIL Image (RGB)
        size         — Output spatial size (resize before FFT)
        log_scale    — Apply log(1 + |F|) for perceptual scaling
        center_shift — Shift zero-frequency to center (fftshift)

    Returns:
        tensor — (3, size, size) float32 tensor, normalized to [0, 1]
    """
    # Resize to fixed size
    img_resized = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32) / 255.0  # (H, W, 3)

    channels = []
    for c in range(3):
        channel = arr[:, :, c]

        # 2D FFT
        fft = np.fft.fft2(channel)

        # Shift zero-frequency to center
        if center_shift:
            fft = np.fft.fftshift(fft)

        # Magnitude spectrum
        magnitude = np.abs(fft)

        # Log scale to compress dynamic range
        if log_scale:
            magnitude = np.log1p(magnitude)

        # Normalize to [0, 1]
        mn, mx = magnitude.min(), magnitude.max()
        if mx > mn:
            magnitude = (magnitude - mn) / (mx - mn)
        else:
            magnitude = np.zeros_like(magnitude)

        channels.append(magnitude)

    # Stack channels: (3, H, W)
    spectrum = np.stack(channels, axis=0)
    return torch.from_numpy(spectrum).float()


def compute_fft_from_path(image_path: str, size: int = 224) -> torch.Tensor:
    """Convenience wrapper that accepts a file path."""
    img = Image.open(image_path).convert("RGB")
    return compute_fft_features(img, size=size)


def fft_batch_transform(size: int = 224):
    """
    Returns a callable that can be used as a custom transform in a DataLoader.
    Usage:
        fft_fn = fft_batch_transform(size=224)
        fft_tensor = fft_fn(pil_image)
    """
    def _transform(img: Image.Image) -> torch.Tensor:
        return compute_fft_features(img, size=size)
    return _transform


def visualize_fft(image_path: str, save_path: str = None) -> np.ndarray:
    """
    Compute and optionally save the FFT spectrum as a grayscale image.
    Useful for debugging / visualization.

    Returns:
        (H, W, 3) uint8 numpy array of the magnitude spectrum visualization
    """
    img = Image.open(image_path).convert("RGB")
    spectrum = compute_fft_features(img, size=224)  # (3, 224, 224)
    # Average across channels for visualization
    avg = spectrum.mean(dim=0).numpy()  # (224, 224)
    # Scale to [0, 255]
    vis = (avg * 255).astype(np.uint8)
    vis_rgb = np.stack([vis, vis, vis], axis=-1)

    if save_path:
        Image.fromarray(vis_rgb).save(save_path)

    return vis_rgb


if __name__ == "__main__":
    import torch
    # Test with a synthetic image
    dummy = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    t = compute_fft_features(dummy, size=224)
    print(f"[FFT] output tensor shape: {t.shape}")
    print(f"[FFT] value range: [{t.min():.3f}, {t.max():.3f}]")
