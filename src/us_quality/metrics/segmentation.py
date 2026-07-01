"""Segmentation metric implementations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def _to_label_array(array: Any) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        tensor = array.detach().cpu()
        if tensor.ndim >= 4:
            tensor = tensor.argmax(dim=1)
        return tensor.numpy().astype(np.int64, copy=False)

    np_array = np.asarray(array)
    if np_array.ndim >= 4:
        np_array = np_array.argmax(axis=1)
    return np_array.astype(np.int64, copy=False)


def _validate_shapes(pred: np.ndarray, target: np.ndarray) -> None:
    if pred.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match, got {pred.shape} and {target.shape}."
        )


def multiclass_confusion_components(
    pred: Any,
    target: Any,
    num_classes: int,
) -> dict[str, np.ndarray]:
    """Compute TP/FP/FN/TN arrays for each class."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}.")

    pred_labels = _to_label_array(pred)
    target_labels = _to_label_array(target)
    _validate_shapes(pred_labels, target_labels)

    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)
    tn = np.zeros(num_classes, dtype=np.float64)

    for class_id in range(num_classes):
        pred_positive = pred_labels == class_id
        target_positive = target_labels == class_id
        tp[class_id] = np.logical_and(pred_positive, target_positive).sum()
        fp[class_id] = np.logical_and(pred_positive, ~target_positive).sum()
        fn[class_id] = np.logical_and(~pred_positive, target_positive).sum()
        tn[class_id] = np.logical_and(~pred_positive, ~target_positive).sum()

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def dice_per_class(
    pred: Any,
    target: Any,
    num_classes: int,
    eps: float = 1e-7,
) -> dict[int, float]:
    """Compute Dice score for each class."""
    components = multiclass_confusion_components(pred, target, num_classes)
    tp = components["tp"]
    fp = components["fp"]
    fn = components["fn"]
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return {class_id: float(dice[class_id]) for class_id in range(num_classes)}


def iou_per_class(
    pred: Any,
    target: Any,
    num_classes: int,
    eps: float = 1e-7,
) -> dict[int, float]:
    """Compute intersection-over-union for each class."""
    components = multiclass_confusion_components(pred, target, num_classes)
    tp = components["tp"]
    fp = components["fp"]
    fn = components["fn"]
    iou = (tp + eps) / (tp + fp + fn + eps)
    return {class_id: float(iou[class_id]) for class_id in range(num_classes)}


def summarize_segmentation_metrics(
    pred: Any,
    target: Any,
    num_classes: int,
    label_names: Mapping[int, str],
) -> dict[str, float]:
    """Return named per-class Dice/IoU metrics and foreground means."""
    dice_scores = dice_per_class(pred, target, num_classes)
    iou_scores = iou_per_class(pred, target, num_classes)
    summary: dict[str, float] = {}

    for class_id in range(num_classes):
        label_name = label_names.get(class_id, f"class_{class_id}")
        summary[f"dice_{label_name}"] = dice_scores[class_id]
    for class_id in range(num_classes):
        label_name = label_names.get(class_id, f"class_{class_id}")
        summary[f"iou_{label_name}"] = iou_scores[class_id]

    foreground_classes = [class_id for class_id in range(1, num_classes)]
    if foreground_classes:
        summary["mean_foreground_dice"] = float(
            np.mean([dice_scores[class_id] for class_id in foreground_classes])
        )
        summary["mean_foreground_iou"] = float(
            np.mean([iou_scores[class_id] for class_id in foreground_classes])
        )
    else:
        summary["mean_foreground_dice"] = float("nan")
        summary["mean_foreground_iou"] = float("nan")

    return summary
