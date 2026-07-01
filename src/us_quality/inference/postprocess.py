"""Prediction post-processing utilities."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from us_quality.constants import NUM_CLASSES


def keep_largest_component_per_class(
    pred_mask: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Keep only the largest connected component for each foreground class."""
    mask = np.asarray(pred_mask).astype(np.int64, copy=False)
    if mask.ndim != 2:
        raise ValueError(f"pred_mask must be 2D, got shape {mask.shape}.")

    cleaned = np.zeros_like(mask, dtype=np.int64)
    for class_id in range(1, num_classes):
        class_mask = mask == class_id
        if not np.any(class_mask):
            continue
        labeled, num_components = ndimage.label(class_mask)
        if num_components == 0:
            continue
        component_sizes = np.bincount(labeled.ravel())
        component_sizes[0] = 0
        largest_label = int(component_sizes.argmax())
        cleaned[labeled == largest_label] = class_id
    return cleaned


def postprocess_mask(
    pred_mask: np.ndarray,
    num_classes: int = NUM_CLASSES,
    keep_largest: bool = False,
) -> np.ndarray:
    """Apply optional mask cleanup."""
    if keep_largest:
        return keep_largest_component_per_class(pred_mask, num_classes=num_classes)
    return np.asarray(pred_mask).astype(np.int64, copy=False)
