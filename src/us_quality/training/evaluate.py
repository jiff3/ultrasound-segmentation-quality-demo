"""Evaluation entry point for trained segmentation checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from us_quality.constants import LABEL_NAMES, NUM_CLASSES
from us_quality.data.camus_dataset import CAMUSDataset
from us_quality.data.discover import discover_camus_samples
from us_quality.data.splits import add_patient_split
from us_quality.metrics.segmentation import (
    dice_per_class,
    iou_per_class,
    multiclass_confusion_components,
    summarize_segmentation_metrics,
)
from us_quality.models.unet import SmallUNet
from us_quality.training.checkpoint import load_checkpoint
from us_quality.training.losses import CombinedSegLoss


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained SmallUNet checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved checkpoint.")
    parser.add_argument("--data-root", required=True, help="CAMUS or synthetic CAMUS data root.")
    parser.add_argument("--split", default="val", help="Split to evaluate: train, val, or all.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override checkpoint image size.",
    )
    parser.add_argument("--max-patients", type=int, default=None, help="Optional patient limit.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory. Defaults to checkpoint parent / evaluation.",
    )
    return parser


def _get_pyplot() -> Any:
    matplotlib_cache = Path("outputs/.matplotlib")
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache.resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _normalize_label_names(label_names: dict | None, num_classes: int) -> dict[int, str]:
    source = label_names or LABEL_NAMES
    normalized: dict[int, str] = {}
    for class_id in range(num_classes):
        normalized[class_id] = str(
            source.get(class_id, source.get(str(class_id), f"class_{class_id}"))
        )
    return normalized


def _filter_max_patients(df: pd.DataFrame, max_patients: int | None) -> pd.DataFrame:
    if max_patients is None:
        return df
    if max_patients < 1:
        raise ValueError(f"--max-patients must be >= 1 when provided, got {max_patients}.")
    selected_patients = sorted(df["patient_id"].astype(str).unique())[:max_patients]
    return df[df["patient_id"].astype(str).isin(selected_patients)].reset_index(drop=True)


def _load_or_build_index(
    checkpoint_path: Path,
    data_root: str | Path,
    config: dict[str, Any],
    max_patients: int | None,
) -> pd.DataFrame:
    index_path = checkpoint_path.parent / "index.csv"
    if index_path.exists():
        index_df = pd.read_csv(index_path)
        return _filter_max_patients(index_df, max_patients)

    samples = discover_camus_samples(
        data_root,
        max_patients=max_patients or config.get("max_patients"),
    )
    if samples.empty:
        raise RuntimeError(
            "Could not find paired CAMUS image/mask files. Run scripts/create_synthetic_camus.py "
            "for smoke testing or place CAMUS under data/camus."
        )
    return add_patient_split(
        samples,
        val_fraction=float(config.get("val_fraction", 0.2)),
        seed=int(config.get("seed", 42)),
    )


def _select_split(index_df: pd.DataFrame, split: str) -> pd.DataFrame:
    if split == "all":
        return index_df.reset_index(drop=True)
    if "split" not in index_df.columns:
        raise ValueError("Evaluation index does not contain a 'split' column.")
    split_df = index_df[index_df["split"] == split].reset_index(drop=True)
    if split_df.empty:
        available = ", ".join(sorted(index_df["split"].astype(str).unique()))
        raise ValueError(f"No samples found for split '{split}'. Available splits: {available}.")
    return split_df


def _build_model(checkpoint: dict[str, Any], image_size: int) -> SmallUNet:
    config = checkpoint.get("config", {})
    model = SmallUNet(
        in_channels=1,
        num_classes=int(checkpoint.get("num_classes", NUM_CLASSES)),
        base_channels=int(config.get("base_channels", 16)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    checkpoint["image_size"] = image_size
    return model


@torch.no_grad()
def _run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedSegLoss,
    device: torch.device,
    num_classes: int,
    label_names: dict[int, str],
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for batch in tqdm(loader, desc="eval", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        batch_size = images.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        preds.append(logits.argmax(dim=1).cpu())
        targets.append(masks.cpu())

    pred_tensor = torch.cat(preds, dim=0)
    target_tensor = torch.cat(targets, dim=0)
    metrics = summarize_segmentation_metrics(pred_tensor, target_tensor, num_classes, label_names)
    metrics["val_loss"] = total_loss / max(total_samples, 1)
    return metrics, pred_tensor, target_tensor


def _class_summary(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    label_names: dict[int, str],
) -> pd.DataFrame:
    components = multiclass_confusion_components(pred, target, num_classes)
    dice = dice_per_class(pred, target, num_classes)
    iou = iou_per_class(pred, target, num_classes)
    rows = []
    for class_id in range(num_classes):
        rows.append(
            {
                "class_id": class_id,
                "label": label_names[class_id],
                "tp": int(components["tp"][class_id]),
                "fp": int(components["fp"][class_id]),
                "fn": int(components["fn"][class_id]),
                "tn": int(components["tn"][class_id]),
                "dice": dice[class_id],
                "iou": iou[class_id],
            }
        )
    return pd.DataFrame(rows)


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    colors = np.array(
        [
            [0, 0, 0],
            [39, 125, 255],
            [255, 193, 7],
            [220, 72, 127],
        ],
        dtype=np.float32,
    )
    return colors[np.clip(mask.astype(np.int64), 0, len(colors) - 1)] / 255.0


def _overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = np.repeat(np.clip(image, 0.0, 1.0)[..., None], 3, axis=2)
    colored = _mask_to_rgb(mask)
    foreground = mask > 0
    result = base.copy()
    result[foreground] = (1.0 - alpha) * base[foreground] + alpha * colored[foreground]
    return np.clip(result, 0.0, 1.0)


@torch.no_grad()
def _save_example_overlays(
    model: torch.nn.Module,
    dataset: CAMUSDataset,
    out_dir: Path,
    device: torch.device,
    max_examples: int = 3,
) -> None:
    plt = _get_pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for index in range(min(max_examples, len(dataset))):
        sample = dataset[index]
        image_tensor = sample["image"].unsqueeze(0).to(device)
        logits = model(image_tensor)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        image = sample["image"].squeeze(0).cpu().numpy()
        mask = sample["mask"].cpu().numpy()

        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Original")
        axes[1].imshow(mask, cmap="viridis", vmin=0, vmax=NUM_CLASSES - 1)
        axes[1].set_title("Ground truth")
        axes[2].imshow(pred, cmap="viridis", vmin=0, vmax=NUM_CLASSES - 1)
        axes[2].set_title("Prediction")
        axes[3].imshow(_overlay(image, pred))
        axes[3].set_title("Overlay")
        for axis in axes:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"evaluation_example_{index + 1:03d}.png", dpi=150)
        plt.close(fig)


def _save_metrics(metrics: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
    pd.DataFrame([metrics]).to_csv(out_dir / "evaluation_metrics.csv", index=False)


def _print_metrics(metrics: dict[str, Any]) -> None:
    print(f"Evaluation split: {metrics['split']}")
    print(f"Samples: {metrics['num_samples']}")
    display_keys = [
        "val_loss",
        "dice_background",
        "dice_lv_cavity",
        "dice_lv_myocardium",
        "dice_left_atrium",
        "iou_background",
        "iou_lv_cavity",
        "iou_lv_myocardium",
        "iou_left_atrium",
        "mean_foreground_dice",
        "mean_foreground_iou",
    ]
    for key in display_keys:
        if key in metrics:
            print(f"{key}: {metrics[key]:.4f}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    image_size = int(
        args.image_size or checkpoint.get("image_size") or config.get("image_size", 256)
    )
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    label_names = _normalize_label_names(checkpoint.get("label_names"), num_classes)
    out_dir = Path(args.out_dir) if args.out_dir else checkpoint_path.parent / "evaluation"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index_df = _load_or_build_index(
        checkpoint_path=checkpoint_path,
        data_root=args.data_root,
        config=config,
        max_patients=args.max_patients,
    )
    eval_df = _select_split(index_df, args.split)
    dataset = CAMUSDataset(eval_df, image_size=image_size, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = _build_model(checkpoint, image_size=image_size).to(device)
    criterion = CombinedSegLoss()
    metrics, pred_tensor, target_tensor = _run_evaluation(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        label_names=label_names,
    )
    report: dict[str, Any] = {
        "split": args.split,
        "num_samples": len(eval_df),
        "checkpoint": str(checkpoint_path),
        "data_root": str(args.data_root),
        "image_size": image_size,
        **metrics,
    }
    class_summary = _class_summary(pred_tensor, target_tensor, num_classes, label_names)
    _save_metrics(report, out_dir)
    class_summary.to_csv(out_dir / "class_summary.csv", index=False)
    _save_example_overlays(model, dataset, out_dir / "examples", device)
    _print_metrics(report)
    print(f"Saved evaluation report to {out_dir / 'evaluation_metrics.json'}")


if __name__ == "__main__":
    main()
