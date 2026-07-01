"""Checkpoint utilities for training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from us_quality.constants import LABEL_NAMES, NUM_CLASSES


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None,
    epoch: int,
    config: dict[str, Any],
    metrics: dict[str, Any],
    calibration: dict[str, Any] | None,
) -> None:
    """Save a model checkpoint with training metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "config": config,
        "metrics": metrics,
        "label_names": LABEL_NAMES,
        "num_classes": NUM_CLASSES,
        "image_size": config.get("image_size"),
        "calibration": calibration or {},
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load a checkpoint saved by ``save_checkpoint``."""
    return torch.load(Path(path), map_location=map_location, weights_only=False)
