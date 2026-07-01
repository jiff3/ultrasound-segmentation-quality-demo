"""Quality feedback heuristics for ultrasound segmentation predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import torch
from scipy import ndimage

from us_quality.constants import LABEL_NAMES, NUM_CLASSES

Severity = Literal["info", "warning", "critical"]


@dataclass(frozen=True)
class FeedbackItem:
    label: str
    severity: Severity
    message: str
    value: float | None
    threshold: float | None


@dataclass(frozen=True)
class QualityReport:
    overall_label: str
    mean_confidence: float
    foreground_area_ratio: float
    class_area_ratios: dict[str, float]
    contrast_score: float
    boundary_entropy: float
    inference_ms: float | None
    items: list[FeedbackItem]
    raw: dict

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        data = asdict(self)
        data["items"] = [asdict(item) for item in self.items]
        return data


def _to_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _probs_to_chw(probs: np.ndarray | torch.Tensor) -> np.ndarray:
    array = _to_numpy(probs).astype(np.float32, copy=False)
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError(f"Expected single-example probabilities, got shape {array.shape}.")
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected probabilities with shape [C,H,W], got {array.shape}.")
    return np.clip(array, 1e-8, 1.0)


def _mask_to_hw(pred_mask: np.ndarray | torch.Tensor) -> np.ndarray:
    array = _to_numpy(pred_mask)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(f"Expected single-example mask, got shape {array.shape}.")
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Expected prediction mask with shape [H,W], got {array.shape}.")
    return array.astype(np.int64, copy=False)


def _image_to_unit_range(image: np.ndarray | torch.Tensor) -> np.ndarray:
    array = np.squeeze(_to_numpy(image)).astype(np.float32, copy=False)
    if array.ndim != 2:
        raise ValueError(f"Expected image with shape [H,W], got {array.shape}.")
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros(array.shape, dtype=np.float32)
    return np.clip(np.nan_to_num(array, nan=0.0), 0.0, 1.0).astype(np.float32)


def _calibration_value(calibration: dict | None, key: str, default: float) -> float:
    if calibration is None:
        return default
    value = calibration.get(key, default)
    return float(value)


def compute_contrast_score(image: np.ndarray) -> float:
    """Compute p95-p5 contrast on a normalized image."""
    image_array = _image_to_unit_range(image)
    finite = image_array[np.isfinite(image_array)]
    if finite.size == 0:
        return 0.0
    p5, p95 = np.percentile(finite, [5, 95])
    return float(np.clip(p95 - p5, 0.0, 1.0))


def compute_prediction_confidence(
    probs: np.ndarray | torch.Tensor,
    pred_mask: np.ndarray | torch.Tensor,
) -> float:
    """Mean max probability over predicted foreground pixels."""
    probs_array = _probs_to_chw(probs)
    mask = _mask_to_hw(pred_mask)
    if probs_array.shape[1:] != mask.shape:
        raise ValueError(
            f"Probability map and mask shapes must match, got {probs_array.shape[1:]} "
            f"and {mask.shape}."
        )
    pred_class = probs_array.argmax(axis=0)
    max_prob = probs_array.max(axis=0)
    foreground = pred_class > 0
    if not np.any(foreground):
        return 0.0
    return float(np.mean(max_prob[foreground]))


def compute_entropy_map(probs: np.ndarray | torch.Tensor) -> np.ndarray:
    """Compute normalized per-pixel entropy in [0, 1]."""
    probs_array = _probs_to_chw(probs)
    num_classes = probs_array.shape[0]
    probs_array = probs_array / np.clip(probs_array.sum(axis=0, keepdims=True), 1e-8, None)
    entropy = -np.sum(probs_array * np.log(probs_array), axis=0)
    if num_classes <= 1:
        return np.zeros_like(entropy, dtype=np.float32)
    return (entropy / np.log(num_classes)).astype(np.float32)


def compute_boundary_entropy(
    probs: np.ndarray | torch.Tensor,
    pred_mask: np.ndarray | torch.Tensor,
) -> float:
    """Mean normalized entropy in a thin band around predicted foreground."""
    entropy = compute_entropy_map(probs)
    mask = _mask_to_hw(pred_mask) > 0
    if not np.any(mask):
        return float(np.mean(entropy))

    outer = ndimage.binary_dilation(mask)
    inner = ndimage.binary_erosion(mask)
    boundary = np.logical_xor(outer, inner)
    if not np.any(boundary):
        return float(np.mean(entropy))
    return float(np.mean(entropy[boundary]))


def compute_area_ratios(
    pred_mask: np.ndarray | torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> dict[str, float]:
    """Return total foreground ratio and per-class area ratios."""
    mask = _mask_to_hw(pred_mask)
    total_pixels = float(mask.size)
    if total_pixels == 0:
        raise ValueError("pred_mask must contain at least one pixel.")
    ratios = {"foreground": float(np.mean(mask > 0))}
    for class_id in range(num_classes):
        ratios[f"class_{class_id}"] = float(np.mean(mask == class_id))
    return ratios


def _foreground_class_area_ratios(
    area_ratios: dict[str, float],
    num_classes: int,
) -> dict[str, float]:
    return {
        LABEL_NAMES.get(class_id, f"class_{class_id}"): area_ratios.get(f"class_{class_id}", 0.0)
        for class_id in range(1, num_classes)
    }


def _area_bounds(calibration: dict | None) -> tuple[float, float]:
    if calibration is None:
        return 0.005, 0.45
    low = float(
        calibration.get("foreground_area_p01", calibration.get("foreground_area_low", 0.005))
    )
    high = float(
        calibration.get("foreground_area_p99", calibration.get("foreground_area_high", 0.45))
    )
    return max(0.0, low), min(1.0, high)


def _class_area_bounds(calibration: dict | None, class_id: int) -> tuple[float, float] | None:
    if calibration is None:
        return None
    class_low = calibration.get("class_area_p01", {})
    class_high = calibration.get("class_area_p99", {})
    low = (
        class_low.get(str(class_id), class_low.get(class_id))
        if isinstance(class_low, dict)
        else None
    )
    high = (
        class_high.get(str(class_id), class_high.get(class_id))
        if isinstance(class_high, dict)
        else None
    )
    if low is None or high is None:
        return None
    return float(low), float(high)


def _add_class_area_feedback(
    items: list[FeedbackItem],
    area_ratios: dict[str, float],
    calibration: dict | None,
    num_classes: int,
) -> None:
    if calibration is None:
        return

    for class_id in range(1, num_classes):
        bounds = _class_area_bounds(calibration, class_id)
        if bounds is None:
            continue
        low, high = bounds
        class_ratio = area_ratios[f"class_{class_id}"]
        label_name = LABEL_NAMES.get(class_id, f"class_{class_id}")
        if class_ratio < low:
            items.append(
                FeedbackItem(
                    label="Implausible structure area",
                    severity="warning",
                    message=f"Predicted {label_name} area is below the calibrated range.",
                    value=class_ratio,
                    threshold=low,
                )
            )
        elif class_ratio > high:
            items.append(
                FeedbackItem(
                    label="Implausible structure area",
                    severity="warning",
                    message=f"Predicted {label_name} area is above the calibrated range.",
                    value=class_ratio,
                    threshold=high,
                )
            )


def generate_quality_report(
    image: np.ndarray,
    probs: np.ndarray | torch.Tensor,
    pred_mask: np.ndarray | torch.Tensor,
    inference_ms: float | None = None,
    calibration: dict | None = None,
) -> QualityReport:
    """Generate heuristic quality feedback from image, probabilities, and mask."""
    mask = _mask_to_hw(pred_mask)
    probs_array = _probs_to_chw(probs)
    if probs_array.shape[1:] != mask.shape:
        raise ValueError(
            f"Probability map and mask shapes must match, got {probs_array.shape[1:]} "
            f"and {mask.shape}."
        )
    mean_confidence = compute_prediction_confidence(probs, mask)
    contrast_score = compute_contrast_score(image)
    boundary_entropy = compute_boundary_entropy(probs, mask)
    area_ratios = compute_area_ratios(mask, num_classes=probs_array.shape[0])
    foreground_area_ratio = area_ratios["foreground"]
    class_area_ratios = _foreground_class_area_ratios(area_ratios, num_classes=probs_array.shape[0])
    items: list[FeedbackItem] = []

    if mean_confidence >= 0.75:
        items.append(
            FeedbackItem(
                label="High confidence",
                severity="info",
                message=f"Mean foreground confidence is {mean_confidence:.2f}.",
                value=mean_confidence,
                threshold=0.75,
            )
        )
    elif mean_confidence >= 0.50:
        items.append(
            FeedbackItem(
                label="Moderate confidence",
                severity="warning",
                message=f"Mean foreground confidence is {mean_confidence:.2f}.",
                value=mean_confidence,
                threshold=0.75,
            )
        )
    else:
        items.append(
            FeedbackItem(
                label="Low confidence",
                severity="critical",
                message=f"Mean foreground confidence is {mean_confidence:.2f}.",
                value=mean_confidence,
                threshold=0.50,
            )
        )

    contrast_threshold = _calibration_value(calibration, "contrast_low_threshold", 0.20)
    if contrast_score < contrast_threshold:
        items.append(
            FeedbackItem(
                label="Low contrast",
                severity="warning",
                message="Image contrast is below the configured threshold.",
                value=contrast_score,
                threshold=contrast_threshold,
            )
        )

    entropy_threshold = _calibration_value(calibration, "boundary_entropy_high_threshold", 0.55)
    if boundary_entropy > entropy_threshold:
        items.append(
            FeedbackItem(
                label="Uncertain boundary",
                severity="warning",
                message="Prediction entropy is high near the segmentation boundary.",
                value=boundary_entropy,
                threshold=entropy_threshold,
            )
        )

    area_low, area_high = _area_bounds(calibration)
    if foreground_area_ratio < area_low:
        severity: Severity = "critical" if foreground_area_ratio == 0 else "warning"
        items.append(
            FeedbackItem(
                label="Possible poor view quality",
                severity=severity,
                message="Predicted foreground area is below the expected range.",
                value=foreground_area_ratio,
                threshold=area_low,
            )
        )
    elif foreground_area_ratio > area_high:
        items.append(
            FeedbackItem(
                label="Possible poor view quality",
                severity="warning",
                message="Predicted foreground area is above the expected range.",
                value=foreground_area_ratio,
                threshold=area_high,
            )
        )

    _add_class_area_feedback(
        items=items,
        area_ratios=area_ratios,
        calibration=calibration,
        num_classes=probs_array.shape[0],
    )

    severities = {item.severity for item in items}
    if "critical" in severities:
        overall_label = "Poor/uncertain view"
    elif "warning" in severities:
        overall_label = "Review recommended"
    elif mean_confidence >= 0.75:
        overall_label = "High confidence"
    else:
        overall_label = "Review recommended"

    raw = {
        "area_ratios": area_ratios,
        "calibration": calibration or {},
        "num_items": len(items),
    }
    return QualityReport(
        overall_label=overall_label,
        mean_confidence=mean_confidence,
        foreground_area_ratio=foreground_area_ratio,
        class_area_ratios=class_area_ratios,
        contrast_score=contrast_score,
        boundary_entropy=boundary_entropy,
        inference_ms=inference_ms,
        items=items,
        raw=raw,
    )
