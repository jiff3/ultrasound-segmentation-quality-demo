"""Preprocessing utilities for ultrasound images and segmentation masks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from skimage.transform import resize


def _image_size_to_hw(image_size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}.")
        return image_size, image_size
    if len(image_size) != 2:
        raise ValueError(f"image_size must be an int or length-2 sequence, got {image_size}.")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_size dimensions must be positive, got {image_size}.")
    return height, width


def _image_to_2d(image: np.ndarray) -> np.ndarray:
    array = np.squeeze(np.asarray(image))
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[-1] in {3, 4}:
        rgb = array[..., :3].astype(np.float32)
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if array.ndim == 3:
        return np.squeeze(array[array.shape[0] // 2])
    raise ValueError(f"Expected image to be 2D after squeezing, got shape {array.shape}.")


def _mask_to_2d(mask: np.ndarray) -> np.ndarray:
    array = np.squeeze(np.asarray(mask))
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[-1] in {3, 4}:
        return array[..., 0]
    if array.ndim == 3:
        return np.squeeze(array[array.shape[0] // 2])
    raise ValueError(f"Expected mask to be 2D after squeezing, got shape {array.shape}.")


def robust_normalize(image: np.ndarray) -> np.ndarray:
    """Clip to the 1st/99th percentiles and scale to [0, 1]."""
    array = _image_to_2d(np.asarray(image)).astype(np.float32, copy=False)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros(array.shape, dtype=np.float32)

    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros(array.shape, dtype=np.float32)

    clipped = np.clip(np.nan_to_num(array, nan=float(low)), low, high)
    normalized = (clipped - low) / (high - low)
    return normalized.astype(np.float32)


def resize_image(image: np.ndarray, image_size: int | Sequence[int]) -> np.ndarray:
    """Resize an image with bilinear interpolation."""
    height, width = _image_size_to_hw(image_size)
    array = _image_to_2d(np.asarray(image)).astype(np.float32, copy=False)
    resized = resize(
        array,
        (height, width),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )
    return resized.astype(np.float32)


def resize_mask(mask: np.ndarray, image_size: int | Sequence[int]) -> np.ndarray:
    """Resize a mask with nearest-neighbor interpolation."""
    height, width = _image_size_to_hw(image_size)
    array = _mask_to_2d(np.asarray(mask))
    resized = resize(
        array,
        (height, width),
        order=0,
        mode="edge",
        anti_aliasing=False,
        preserve_range=True,
    )
    return np.rint(resized).astype(np.int64)


def preprocess_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    image_size: int | Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize and resize an image/mask pair into PyTorch tensors."""
    normalized = robust_normalize(image)
    image_array = np.clip(resize_image(normalized, image_size), 0.0, 1.0)
    mask_array = resize_mask(mask, image_size)
    image_tensor = torch.from_numpy(image_array[None, ...].astype(np.float32, copy=False))
    mask_tensor = torch.from_numpy(mask_array.astype(np.int64, copy=False))
    return image_tensor, mask_tensor


def preprocess_image_only(
    image: np.ndarray,
    image_size: int | Sequence[int],
) -> torch.Tensor:
    """Normalize and resize an image into a PyTorch tensor."""
    normalized = robust_normalize(image)
    image_array = np.clip(resize_image(normalized, image_size), 0.0, 1.0)
    return torch.from_numpy(image_array[None, ...].astype(np.float32, copy=False))
