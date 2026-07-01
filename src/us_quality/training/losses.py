"""Loss functions for multi-class segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DiceLoss(nn.Module):
    """Soft multiclass Dice loss from logits and integer masks."""

    def __init__(self, ignore_background: bool = True, eps: float = 1e-7) -> None:
        super().__init__()
        self.ignore_background = ignore_background
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"logits must have shape [B,C,H,W], got {tuple(logits.shape)}.")
        if targets.ndim != 3:
            raise ValueError(f"targets must have shape [B,H,W], got {tuple(targets.shape)}.")
        if logits.shape[0] != targets.shape[0] or logits.shape[2:] != targets.shape[1:]:
            raise ValueError(
                "logits and targets spatial dimensions must match, got "
                f"{tuple(logits.shape)} and {tuple(targets.shape)}."
            )

        num_classes = logits.shape[1]
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.long(), num_classes=num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.to(dtype=probabilities.dtype, device=probabilities.device)

        dims = (0, 2, 3)
        intersection = torch.sum(probabilities * one_hot, dim=dims)
        cardinality = torch.sum(probabilities + one_hot, dim=dims)
        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)

        if self.ignore_background and num_classes > 1:
            dice = dice[1:]
        return 1.0 - dice.mean()


class CombinedSegLoss(nn.Module):
    """Weighted sum of cross-entropy and Dice losses."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        ignore_background: bool = True,
    ) -> None:
        super().__init__()
        if ce_weight < 0 or dice_weight < 0:
            raise ValueError("ce_weight and dice_weight must be non-negative.")
        if ce_weight == 0 and dice_weight == 0:
            raise ValueError("At least one of ce_weight or dice_weight must be positive.")

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.cross_entropy = nn.CrossEntropyLoss()
        self.dice = DiceLoss(ignore_background=ignore_background)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = logits.new_tensor(0.0)
        if self.ce_weight > 0:
            loss = loss + self.ce_weight * self.cross_entropy(logits, targets.long())
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits, targets)
        return loss
