"""Visualization helpers for segmentation masks and uncertainty maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (39, 125, 255),
    2: (255, 193, 7),
    3: (220, 72, 127),
}


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize a 2D image to uint8 for display."""
    array = np.squeeze(np.asarray(image)).astype(np.float32, copy=False)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {array.shape}.")
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros(array.shape, dtype=np.uint8)
    low = float(finite.min())
    high = float(finite.max())
    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)
    scaled = (np.nan_to_num(array, nan=low) - low) / (high - low)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def mask_to_rgb(
    mask: np.ndarray,
    colors: dict[int, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Convert an integer label mask to an RGB image."""
    colors = colors or CLASS_COLORS
    mask_array = np.squeeze(np.asarray(mask)).astype(np.int64, copy=False)
    if mask_array.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_array.shape}.")
    rgb = np.zeros((*mask_array.shape, 3), dtype=np.uint8)
    for class_id, color in colors.items():
        rgb[mask_array == class_id] = color
    return rgb


def create_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    colors: dict[int, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Blend foreground mask colors onto a grayscale image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    image_uint8 = normalize_to_uint8(image)
    base = np.repeat(image_uint8[..., None], 3, axis=2).astype(np.float32)
    mask_array = np.squeeze(np.asarray(mask)).astype(np.int64, copy=False)
    if image_uint8.shape != mask_array.shape:
        raise ValueError(
            f"Image and mask shapes must match for overlay, got {image_uint8.shape} "
            f"and {mask_array.shape}."
        )
    colored = mask_to_rgb(mask_array, colors=colors).astype(np.float32)
    foreground = mask_array > 0
    overlay = base.copy()
    overlay[foreground] = (1.0 - alpha) * base[foreground] + alpha * colored[foreground]
    return np.clip(overlay, 0, 255).astype(np.uint8)


def entropy_to_heatmap(entropy: np.ndarray) -> np.ndarray:
    """Create a simple perceptual heatmap from normalized entropy values."""
    values = np.clip(np.squeeze(np.asarray(entropy)).astype(np.float32), 0.0, 1.0)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D entropy map, got shape {values.shape}.")
    stops = np.array(
        [
            [0, 0, 0],
            [45, 23, 82],
            [143, 41, 120],
            [238, 104, 74],
            [252, 225, 110],
        ],
        dtype=np.float32,
    )
    scaled = values * (len(stops) - 1)
    lower = np.floor(scaled).astype(np.int64)
    upper = np.clip(lower + 1, 0, len(stops) - 1)
    weight = (scaled - lower)[..., None]
    heatmap = (1.0 - weight) * stops[lower] + weight * stops[upper]
    return np.clip(heatmap, 0, 255).astype(np.uint8)


def save_rgb_png(array: np.ndarray, out_path: str | Path) -> None:
    """Save an RGB array as PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array).astype(np.uint8), mode="RGB").save(out_path)


def save_grayscale_png(image: np.ndarray, out_path: str | Path) -> None:
    """Save a normalized grayscale image as PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(normalize_to_uint8(image), mode="L").save(out_path)
