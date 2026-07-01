"""Training entry point for the ultrasound segmentation quality demo."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from us_quality.constants import LABEL_NAMES, NUM_CLASSES
from us_quality.data.camus_dataset import CAMUSDataset
from us_quality.data.discover import discover_camus_samples
from us_quality.data.splits import add_patient_split
from us_quality.feedback.calibration import fit_area_and_contrast_calibration, save_calibration
from us_quality.metrics.segmentation import summarize_segmentation_metrics
from us_quality.models.unet import SmallUNet
from us_quality.training.checkpoint import save_checkpoint
from us_quality.training.losses import CombinedSegLoss


def _get_pyplot() -> Any:
    matplotlib_cache = Path("outputs/.matplotlib")
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache.resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SmallUNet on CAMUS-style data.")
    parser.add_argument("--data-root", required=True, help="CAMUS or synthetic CAMUS data root.")
    parser.add_argument("--out-dir", default="outputs/experiment", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--image-size", type=int, default=256, help="Training image size.")
    parser.add_argument("--max-patients", type=int, default=None, help="Limit patient count.")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Validation patient fraction.",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--base-channels", type=int, default=16, help="U-Net base channels.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda, cuda:0, etc.")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable simple train-time augmentation.",
    )
    parser.add_argument(
        "--overfit-batch",
        action="store_true",
        help="Train and validate on one batch.",
    )
    return parser


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _make_config(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    return {
        "data_root": args.data_root,
        "out_dir": args.out_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "max_patients": args.max_patients,
        "val_fraction": args.val_fraction,
        "lr": args.lr,
        "base_channels": args.base_channels,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "device": str(device),
        "augment": args.augment,
        "overfit_batch": args.overfit_batch,
    }


def _save_config(config: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=True)


def _prepare_dataloaders(
    split_df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    num_workers: int,
    augment: bool,
    overfit_batch: bool,
) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        val_df = train_df.copy()
    if overfit_batch:
        train_df = train_df.head(batch_size).copy()
        val_df = train_df.copy()

    train_dataset = CAMUSDataset(train_df, image_size=image_size, augment=augment)
    val_dataset = CAMUSDataset(val_df, image_size=image_size, augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, train_df, val_df


def _run_train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedSegLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        batch_size = images.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedSegLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for batch in tqdm(loader, desc="val", leave=False):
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
    metrics = summarize_segmentation_metrics(pred_tensor, target_tensor, NUM_CLASSES, LABEL_NAMES)
    metrics["val_loss"] = total_loss / max(total_samples, 1)
    return metrics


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
def _save_validation_examples(
    model: torch.nn.Module,
    val_dataset: CAMUSDataset,
    out_dir: Path,
    device: torch.device,
    max_examples: int = 3,
) -> None:
    plt = _get_pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for index in range(min(max_examples, len(val_dataset))):
        sample = val_dataset[index]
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
        fig.savefig(out_dir / f"val_example_{index + 1:03d}.png", dpi=150)
        plt.close(fig)


def _save_training_curves(metrics_df: pd.DataFrame, path: Path) -> None:
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(metrics_df["epoch"], metrics_df["train_loss"], marker="o", label="train")
    axes[0].plot(metrics_df["epoch"], metrics_df["val_loss"], marker="o", label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(
        metrics_df["epoch"],
        metrics_df["mean_foreground_dice"],
        marker="o",
        label="mean foreground Dice",
    )
    axes[1].plot(
        metrics_df["epoch"],
        metrics_df["mean_foreground_iou"],
        marker="o",
        label="mean foreground IoU",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")
    _set_seed(args.seed)
    device = _select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = discover_camus_samples(args.data_root, max_patients=args.max_patients)
    if samples.empty:
        raise RuntimeError(
            "Could not find paired CAMUS image/mask files. Run scripts/create_synthetic_camus.py "
            "for smoke testing or place CAMUS under data/camus."
        )

    split_df = add_patient_split(samples, val_fraction=args.val_fraction, seed=args.seed)
    split_df.to_csv(out_dir / "index.csv", index=False)
    train_loader, val_loader, train_df, val_df = _prepare_dataloaders(
        split_df=split_df,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=args.augment,
        overfit_batch=args.overfit_batch,
    )

    patient_count = samples["patient_id"].nunique()
    train_patients = train_df["patient_id"].nunique()
    val_patients = val_df["patient_id"].nunique()
    print(f"Discovered {len(samples)} paired CAMUS samples from {patient_count} patients")
    print(f"Train patients: {train_patients}")
    print(f"Val patients: {val_patients}")
    print(f"Device: {device}")

    config = _make_config(args, device)
    _save_config(config, out_dir / "config.yaml")
    calibration = fit_area_and_contrast_calibration(train_df, image_size=args.image_size)
    save_calibration(calibration, out_dir / "calibration.json")

    model = SmallUNet(
        in_channels=1,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
    ).to(device)
    criterion = CombinedSegLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history: list[dict[str, float | int]] = []
    best_dice = -1.0
    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss = _run_train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = _evaluate(model, val_loader, criterion, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(row)
        metrics_df = pd.DataFrame(history)
        metrics_df.to_csv(out_dir / "metrics.csv", index=False)

        current_dice = float(val_metrics["mean_foreground_dice"])
        print(
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"mean_foreground_dice={current_dice:.4f}"
        )

        save_checkpoint(last_path, model, optimizer, epoch, config, row, calibration)
        if current_dice > best_dice:
            best_dice = current_dice
            save_checkpoint(best_path, model, optimizer, epoch, config, row, calibration)
            print(f"Saved best checkpoint to {best_path}")

    metrics_df = pd.DataFrame(history)
    _save_training_curves(metrics_df, out_dir / "training_curves.png")
    _save_validation_examples(
        model,
        CAMUSDataset(val_df, image_size=args.image_size, augment=False),
        out_dir / "examples",
        device,
    )

    print(f"Saved metrics to {out_dir / 'metrics.csv'}")
    print(f"Saved calibration to {out_dir / 'calibration.json'}")
    print(f"Saved validation examples to {out_dir / 'examples'}")


if __name__ == "__main__":
    main()
