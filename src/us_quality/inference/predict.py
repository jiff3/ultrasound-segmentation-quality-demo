"""Run single-image segmentation inference and quality feedback."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from us_quality.constants import LABEL_NAMES, NUM_CLASSES
from us_quality.data.io import read_medical_image, save_mask_png
from us_quality.data.preprocessing import preprocess_image_only, resize_mask
from us_quality.feedback.quality import compute_entropy_map, generate_quality_report
from us_quality.inference.postprocess import postprocess_mask
from us_quality.metrics.segmentation import summarize_segmentation_metrics
from us_quality.models.unet import SmallUNet
from us_quality.training.checkpoint import load_checkpoint
from us_quality.visualization.overlay import (
    create_overlay,
    entropy_to_heatmap,
    save_grayscale_png,
    save_rgb_png,
)
from us_quality.visualization.reports import save_prediction_panel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run segmentation inference on one image.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--image", required=True, help="Image path.")
    parser.add_argument("--mask", default=None, help="Optional ground-truth mask path.")
    parser.add_argument("--out-dir", default="outputs/prediction", help="Output directory.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override checkpoint image size.",
    )
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda, cuda:0, etc.")
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay opacity.")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Keep only the largest connected component per foreground class.",
    )
    return parser


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _normalize_label_names(label_names: dict | None, num_classes: int) -> dict[int, str]:
    source = label_names or LABEL_NAMES
    normalized: dict[int, str] = {}
    for class_id in range(num_classes):
        normalized[class_id] = str(
            source.get(class_id, source.get(str(class_id), f"class_{class_id}"))
        )
    return normalized


def _build_model(checkpoint: dict[str, Any], num_classes: int) -> SmallUNet:
    config = checkpoint.get("config", {})
    model = SmallUNet(
        in_channels=1,
        num_classes=num_classes,
        base_channels=int(config.get("base_channels", 16)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def _write_report(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, sort_keys=True)


@torch.no_grad()
def _predict(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    image_batch = image_tensor.unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    logits = model(image_batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_ms = (time.perf_counter() - start) * 1000.0
    probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_mask = probabilities.argmax(axis=0).astype(np.int64)
    return probabilities, pred_mask, inference_ms


select_device = _select_device
normalize_label_names = _normalize_label_names
build_model_from_checkpoint = _build_model
predict_model = _predict


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    label_names = _normalize_label_names(checkpoint.get("label_names"), num_classes)
    config = checkpoint.get("config", {})
    image_size = int(
        args.image_size or checkpoint.get("image_size") or config.get("image_size", 256)
    )
    device = _select_device(args.device)

    image = read_medical_image(args.image)
    image_tensor = preprocess_image_only(image, image_size=image_size)
    model = _build_model(checkpoint, num_classes=num_classes).to(device)
    probabilities, pred_mask, inference_ms = _predict(model, image_tensor, device)
    pred_mask = postprocess_mask(pred_mask, num_classes=num_classes, keep_largest=args.cleanup)
    entropy = compute_entropy_map(probabilities)
    display_image = image_tensor.squeeze(0).cpu().numpy()
    quality_report = generate_quality_report(
        display_image,
        probabilities,
        pred_mask,
        inference_ms=inference_ms,
        calibration=checkpoint.get("calibration"),
    )

    metrics: dict[str, float] | None = None
    reference_mask = None
    if args.mask:
        reference_mask = resize_mask(read_medical_image(args.mask), image_size=image_size)
        metrics = summarize_segmentation_metrics(
            pred_mask,
            reference_mask,
            num_classes,
            label_names,
        )

    original_path = out_dir / "original.png"
    mask_path = out_dir / "predicted_mask.png"
    overlay_path = out_dir / "overlay.png"
    entropy_path = out_dir / "entropy_heatmap.png"
    panel_path = out_dir / "panel.png"
    report_path = out_dir / "report.json"

    save_grayscale_png(display_image, original_path)
    save_mask_png(pred_mask, mask_path)
    save_rgb_png(create_overlay(display_image, pred_mask, alpha=args.alpha), overlay_path)
    save_rgb_png(entropy_to_heatmap(entropy), entropy_path)
    save_prediction_panel(
        display_image,
        pred_mask,
        entropy,
        panel_path,
        reference_mask=reference_mask,
        alpha=args.alpha,
    )

    report_payload: dict[str, Any] = quality_report.to_dict()
    report_payload["checkpoint"] = str(args.checkpoint)
    report_payload["image"] = str(args.image)
    report_payload["mask"] = str(args.mask) if args.mask else None
    report_payload["image_size"] = image_size
    report_payload["predicted_mask_path"] = str(mask_path)
    report_payload["overlay_path"] = str(overlay_path)
    report_payload["entropy_heatmap_path"] = str(entropy_path)
    report_payload["panel_path"] = str(panel_path)
    if metrics is not None:
        report_payload["metrics"] = metrics
    _write_report(report_payload, report_path)

    print("Inference completed")
    print(f"Inference time: {inference_ms:.1f} ms")
    print(f"Overall feedback: {quality_report.overall_label}")
    print(f"Mean confidence: {quality_report.mean_confidence:.2f}")
    print(f"Contrast score: {quality_report.contrast_score:.2f}")
    print(f"Boundary entropy: {quality_report.boundary_entropy:.2f}")
    print(f"Foreground area ratio: {quality_report.foreground_area_ratio:.3f}")
    print(f"Saved original: {original_path}")
    print(f"Saved mask: {mask_path}")
    print(f"Saved overlay: {overlay_path}")
    print(f"Saved entropy heatmap: {entropy_path}")
    print(f"Saved report: {report_path}")
    if metrics is not None:
        print("Metrics:")
        for key in [
            "dice_lv_cavity",
            "dice_lv_myocardium",
            "dice_left_atrium",
            "mean_foreground_dice",
            "iou_lv_cavity",
            "iou_lv_myocardium",
            "iou_left_atrium",
            "mean_foreground_iou",
        ]:
            if key in metrics:
                print(f"{key}: {metrics[key]:.4f}")


if __name__ == "__main__":
    main()
