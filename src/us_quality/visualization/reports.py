"""Static report image helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from us_quality.visualization.overlay import (
    create_overlay,
    entropy_to_heatmap,
    mask_to_rgb,
    normalize_to_uint8,
)


def _panel_with_title(array: np.ndarray, title: str, width: int, height: int) -> Image.Image:
    title_height = 28
    panel = Image.new("RGB", (width, height + title_height), color=(255, 255, 255))
    image = Image.fromarray(array).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None
    draw.text((8, 7), title, fill=(20, 20, 20), font=font)
    panel.paste(image, (0, title_height))
    return panel


def save_prediction_panel(
    image: np.ndarray,
    pred_mask: np.ndarray,
    entropy: np.ndarray,
    out_path: str | Path,
    reference_mask: np.ndarray | None = None,
    alpha: float = 0.45,
) -> None:
    """Save a side-by-side panel with original, mask/prediction, overlay, and entropy."""
    image_uint8 = normalize_to_uint8(image)
    original_rgb = np.repeat(image_uint8[..., None], 3, axis=2)
    mask_for_panel = reference_mask if reference_mask is not None else pred_mask
    mask_title = "Ground truth" if reference_mask is not None else "Prediction"
    mask_rgb = mask_to_rgb(mask_for_panel)
    overlay_rgb = create_overlay(image, pred_mask, alpha=alpha)
    entropy_rgb = entropy_to_heatmap(entropy)

    height, width = image_uint8.shape
    panel_width = max(160, width)
    panel_height = max(160, height)
    panels = [
        _panel_with_title(original_rgb, "Original", panel_width, panel_height),
        _panel_with_title(mask_rgb, mask_title, panel_width, panel_height),
        _panel_with_title(overlay_rgb, "Overlay", panel_width, panel_height),
        _panel_with_title(entropy_rgb, "Entropy", panel_width, panel_height),
    ]
    gutter = 8
    total_width = len(panels) * panel_width + (len(panels) - 1) * gutter
    total_height = panels[0].height
    canvas = Image.new("RGB", (total_width, total_height), color=(245, 245, 245))
    x_offset = 0
    for panel in panels:
        canvas.paste(panel, (x_offset, 0))
        x_offset += panel_width + gutter

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
