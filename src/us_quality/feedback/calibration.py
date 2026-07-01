"""Calibration helpers for heuristic quality feedback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from us_quality.constants import NUM_CLASSES
from us_quality.data.io import read_medical_image
from us_quality.data.preprocessing import resize_image, resize_mask, robust_normalize
from us_quality.feedback.quality import compute_area_ratios, compute_contrast_score


def _iter_image_mask_arrays(
    dataset_or_index_df: Any,
    image_size: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    if isinstance(dataset_or_index_df, pd.DataFrame):
        for _, row in dataset_or_index_df.iterrows():
            image = read_medical_image(row["image_path"])
            mask = read_medical_image(row["mask_path"])
            image = resize_image(robust_normalize(image), image_size)
            mask = resize_mask(mask, image_size)
            samples.append((image, mask))
        return samples

    for index in range(len(dataset_or_index_df)):
        sample = dataset_or_index_df[index]
        image = sample["image"]
        mask = sample["mask"]
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()
        samples.append((np.squeeze(image), np.squeeze(mask)))
    return samples


def _percentile(values: list[float], percentile: float, default: float = 0.0) -> float:
    if not values:
        return default
    return float(np.percentile(np.asarray(values, dtype=np.float32), percentile))


def fit_area_and_contrast_calibration(dataset_or_index_df: Any, image_size: int) -> dict:
    """Fit simple percentile bounds from ground-truth masks and source images."""
    samples = _iter_image_mask_arrays(dataset_or_index_df, image_size=image_size)
    contrast_scores: list[float] = []
    foreground_areas: list[float] = []
    class_areas: dict[int, list[float]] = {class_id: [] for class_id in range(1, NUM_CLASSES)}

    for image, mask in samples:
        contrast_scores.append(compute_contrast_score(image))
        ratios = compute_area_ratios(mask, num_classes=NUM_CLASSES)
        foreground_areas.append(ratios["foreground"])
        for class_id in range(1, NUM_CLASSES):
            class_areas[class_id].append(ratios[f"class_{class_id}"])

    class_area_p01 = {
        str(class_id): _percentile(class_areas[class_id], 1, default=0.0)
        for class_id in range(1, NUM_CLASSES)
    }
    class_area_p99 = {
        str(class_id): _percentile(class_areas[class_id], 99, default=1.0)
        for class_id in range(1, NUM_CLASSES)
    }
    return {
        "image_size": image_size,
        "num_samples": len(samples),
        "contrast_p10": _percentile(contrast_scores, 10, default=0.20),
        "contrast_low_threshold": _percentile(contrast_scores, 10, default=0.20),
        "foreground_area_p01": _percentile(foreground_areas, 1, default=0.005),
        "foreground_area_p99": _percentile(foreground_areas, 99, default=0.45),
        "class_area_p01": class_area_p01,
        "class_area_p99": class_area_p99,
    }


def save_calibration(calibration: dict, path: str | Path) -> None:
    """Save calibration as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(calibration, file, indent=2, sort_keys=True)


def load_calibration(path: str | Path) -> dict:
    """Load calibration JSON."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
