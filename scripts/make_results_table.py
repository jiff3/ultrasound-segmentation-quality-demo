"""Create a README-ready markdown results table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a markdown results table.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--metrics-json",
        default=None,
        help="Path to evaluation or inference JSON.",
    )
    source.add_argument("--metrics-csv", default=None, help="Path to evaluation CSV.")
    parser.add_argument("--out", default="README_results.md", help="Output markdown file.")
    return parser


def _load_metrics(args: argparse.Namespace) -> dict:
    if args.metrics_json:
        with Path(args.metrics_json).open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if "metrics" in payload and isinstance(payload["metrics"], dict):
            nested = payload["metrics"].copy()
            for key in ("inference_ms", "split", "num_samples"):
                if key in payload:
                    nested[key] = payload[key]
            return nested
        return payload

    df = pd.read_csv(args.metrics_csv)
    if df.empty:
        raise ValueError(f"Metrics CSV is empty: {args.metrics_csv}")
    return df.iloc[-1].to_dict()


def _format_value(value: object) -> str:
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.3f}"


def _build_markdown(metrics: dict) -> str:
    rows = [
        ("Dice LV cavity", metrics.get("dice_lv_cavity")),
        ("Dice LV myocardium", metrics.get("dice_lv_myocardium")),
        ("Dice left atrium", metrics.get("dice_left_atrium")),
        ("Mean foreground Dice", metrics.get("mean_foreground_dice")),
        ("Mean foreground IoU", metrics.get("mean_foreground_iou")),
    ]
    inference_ms = metrics.get("inference_ms")
    if inference_ms is not None:
        rows.append(("Inference time (ms)", inference_ms))

    lines = ["| Metric | Value |", "|---|---:|"]
    for label, value in rows:
        lines.append(f"| {label} | {_format_value(value)} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    metrics = _load_metrics(args)
    markdown = _build_markdown(metrics)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved results table to {out_path}")


if __name__ == "__main__":
    main()
