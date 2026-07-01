"""Export side-by-side prediction example panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from us_quality.constants import NUM_CLASSES
from us_quality.data.camus_dataset import CAMUSDataset
from us_quality.data.discover import discover_camus_samples
from us_quality.data.splits import add_patient_split
from us_quality.feedback.quality import compute_entropy_map
from us_quality.inference.predict import build_model_from_checkpoint, predict_model, select_device
from us_quality.training.checkpoint import load_checkpoint
from us_quality.visualization.reports import save_prediction_panel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export validation prediction panels.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--data-root", required=True, help="CAMUS or synthetic CAMUS data root.")
    parser.add_argument("--out-dir", default="outputs/examples", help="Output directory.")
    parser.add_argument("--num-examples", type=int, default=5, help="Number of examples to save.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override checkpoint image size.",
    )
    return parser


def _load_validation_index(
    checkpoint_path: Path,
    data_root: str | Path,
    config: dict,
) -> pd.DataFrame:
    index_path = checkpoint_path.parent / "index.csv"
    if index_path.exists():
        index_df = pd.read_csv(index_path)
    else:
        samples = discover_camus_samples(data_root, max_patients=config.get("max_patients"))
        if samples.empty:
            raise RuntimeError(
                "Could not find paired CAMUS image/mask files. Run "
                "scripts/create_synthetic_camus.py "
                "for smoke testing or place CAMUS under data/camus."
            )
        index_df = add_patient_split(
            samples,
            val_fraction=float(config.get("val_fraction", 0.2)),
            seed=int(config.get("seed", 42)),
        )
    val_df = index_df[index_df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        raise RuntimeError("No validation examples were found to export.")
    return val_df


def _write_examples_markdown(out_dir: Path, image_paths: list[Path]) -> Path:
    md_path = out_dir / "examples.md"
    lines = [
        "# Example Predictions",
        "",
        "Generated side-by-side panels: original, ground truth, prediction, overlay, entropy.",
        "",
    ]
    for path in image_paths:
        rel_path = path.name
        label = path.stem.replace("_", " ").title()
        lines.append(f"![{label}]({rel_path})")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


@torch.no_grad()
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.num_examples < 1:
        raise ValueError("--num-examples must be >= 1.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    image_size = int(
        args.image_size or checkpoint.get("image_size") or config.get("image_size", 256)
    )
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    device = select_device("auto")
    model = build_model_from_checkpoint(checkpoint, num_classes=num_classes).to(device)
    model.eval()

    val_df = _load_validation_index(checkpoint_path, args.data_root, config)
    dataset = CAMUSDataset(val_df.head(args.num_examples), image_size=image_size, augment=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        probabilities, pred_mask, _inference_ms = predict_model(model, sample["image"], device)
        entropy = compute_entropy_map(probabilities)
        image = sample["image"].squeeze(0).cpu().numpy()
        mask = sample["mask"].cpu().numpy()
        panel_path = out_dir / f"example_{index + 1:03d}_panel.png"
        save_prediction_panel(image, pred_mask, entropy, panel_path, reference_mask=mask)
        saved_paths.append(panel_path)
        print(f"Saved {panel_path}")

    md_path = _write_examples_markdown(out_dir, saved_paths)
    print(f"Saved markdown snippet to {md_path}")


if __name__ == "__main__":
    main()
