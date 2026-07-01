import torch

from us_quality.constants import LABEL_NAMES, NUM_CLASSES
from us_quality.metrics.segmentation import (
    dice_per_class,
    iou_per_class,
    summarize_segmentation_metrics,
)
from us_quality.training.losses import CombinedSegLoss


def test_perfect_prediction_gives_one_for_dice_and_iou() -> None:
    target = torch.tensor([[[0, 1, 2], [3, 1, 0]]])
    pred = target.clone()

    dice = dice_per_class(pred, target, NUM_CLASSES)
    iou = iou_per_class(pred, target, NUM_CLASSES)
    summary = summarize_segmentation_metrics(pred, target, NUM_CLASSES, LABEL_NAMES)

    assert all(abs(score - 1.0) < 1e-6 for score in dice.values())
    assert all(abs(score - 1.0) < 1e-6 for score in iou.values())
    assert abs(summary["mean_foreground_dice"] - 1.0) < 1e-6
    assert abs(summary["mean_foreground_iou"] - 1.0) < 1e-6
    assert "dice_lv_cavity" in summary
    assert "iou_left_atrium" in summary


def test_wrong_foreground_prediction_gives_low_foreground_scores() -> None:
    target = torch.tensor([[[1, 1, 2, 2], [3, 3, 1, 2]]])
    pred = torch.tensor([[[2, 2, 3, 3], [1, 1, 2, 3]]])

    summary = summarize_segmentation_metrics(pred, target, NUM_CLASSES, LABEL_NAMES)

    assert summary["mean_foreground_dice"] < 0.2
    assert summary["mean_foreground_iou"] < 0.2


def test_combined_seg_loss_returns_finite_scalar() -> None:
    logits = torch.randn(2, NUM_CLASSES, 16, 16, requires_grad=True)
    targets = torch.randint(0, NUM_CLASSES, (2, 16, 16))
    criterion = CombinedSegLoss(ce_weight=1.0, dice_weight=0.5)

    loss = criterion(logits, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
