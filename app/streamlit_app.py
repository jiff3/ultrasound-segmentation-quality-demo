"""Streamlit app for real-time ultrasound segmentation and quality feedback."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from us_quality.constants import LABEL_NAMES, NUM_CLASSES
from us_quality.data.discover import discover_camus_samples
from us_quality.data.io import read_medical_image, save_mask_png
from us_quality.data.preprocessing import preprocess_image_only, resize_mask
from us_quality.feedback.quality import (
    compute_area_ratios,
    compute_entropy_map,
    generate_quality_report,
)
from us_quality.inference.postprocess import postprocess_mask
from us_quality.inference.predict import (
    build_model_from_checkpoint,
    normalize_label_names,
    predict_model,
    select_device,
)
from us_quality.metrics.segmentation import summarize_segmentation_metrics
from us_quality.training.checkpoint import load_checkpoint
from us_quality.visualization.overlay import (
    create_overlay,
    entropy_to_heatmap,
    mask_to_rgb,
    save_grayscale_png,
    save_rgb_png,
)
from us_quality.visualization.reports import save_prediction_panel


@st.cache_data(show_spinner=False)
def read_checkpoint_metadata(checkpoint_path: str) -> dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.exists():
        return {}
    checkpoint = load_checkpoint(path, map_location="cpu")
    return {
        "image_size": int(
            checkpoint.get("image_size") or checkpoint.get("config", {}).get("image_size", 256)
        ),
        "num_classes": int(checkpoint.get("num_classes", NUM_CLASSES)),
    }


@st.cache_resource(show_spinner=False)
def load_model_resource(
    checkpoint_path: str,
    device_arg: str,
) -> tuple[torch.nn.Module, dict, torch.device]:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    device = select_device(device_arg)
    model = build_model_from_checkpoint(checkpoint, num_classes=num_classes).to(device)
    model.eval()
    return model, checkpoint, device


@st.cache_data(show_spinner=False)
def load_dataset_index(data_root: str) -> pd.DataFrame:
    root = Path(data_root)
    if not root.exists():
        return pd.DataFrame()
    return discover_camus_samples(root)


def _uploaded_suffix(filename: str) -> str:
    lower_name = filename.lower()
    if lower_name.endswith(".nii.gz"):
        return ".nii.gz"
    suffix = Path(filename).suffix
    return suffix if suffix else ".png"


def _save_upload(uploaded_file: Any) -> Path:
    upload_dir = Path("outputs/streamlit_uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = _uploaded_suffix(uploaded_file.name)
    safe_stem = Path(uploaded_file.name.replace("\\", "_").replace("/", "_")).stem
    if uploaded_file.name.lower().endswith(".nii.gz"):
        safe_stem = Path(uploaded_file.name[:-7]).stem
    out_path = upload_dir / f"{safe_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{suffix}"
    out_path.write_bytes(uploaded_file.getbuffer())
    return out_path


def _example_label(row: pd.Series) -> str:
    return f"{row['patient_id']} | {row['view']} | {row['phase']}"


def _metrics_table(metrics: dict[str, float]) -> pd.DataFrame:
    rows = []
    for _class_id, label in LABEL_NAMES.items():
        rows.append(
            {
                "Class": label,
                "Dice": metrics.get(f"dice_{label}"),
                "IoU": metrics.get(f"iou_{label}"),
            }
        )
    rows.append(
        {
            "Class": "mean_foreground",
            "Dice": metrics.get("mean_foreground_dice"),
            "IoU": metrics.get("mean_foreground_iou"),
        }
    )
    return pd.DataFrame(rows)


def _feedback_table(items: list[Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Label": item.label,
                "Severity": item.severity,
                "Message": item.message,
                "Value": item.value,
                "Threshold": item.threshold,
            }
            for item in items
        ]
    )


def _area_table(area_ratios: dict[str, float]) -> pd.DataFrame:
    rows = [{"Structure": "foreground", "Area ratio": area_ratios.get("foreground", 0.0)}]
    for class_id in range(NUM_CLASSES):
        label = LABEL_NAMES.get(class_id, f"class_{class_id}")
        rows.append(
            {"Structure": label, "Area ratio": area_ratios.get(f"class_{class_id}", 0.0)}
        )
    return pd.DataFrame(rows)


def _run_inference(
    model: torch.nn.Module,
    checkpoint: dict,
    device: torch.device,
    image_path: Path,
    mask_path: Path | None,
    image_size: int,
    alpha: float,
    cleanup: bool,
) -> dict[str, Any]:
    image = read_medical_image(image_path)
    image_tensor = preprocess_image_only(image, image_size=image_size)
    probabilities, pred_mask, inference_ms = predict_model(model, image_tensor, device)
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    pred_mask = postprocess_mask(pred_mask, num_classes=num_classes, keep_largest=cleanup)
    entropy = compute_entropy_map(probabilities)
    display_image = image_tensor.squeeze(0).cpu().numpy()
    report = generate_quality_report(
        display_image,
        probabilities,
        pred_mask,
        inference_ms=inference_ms,
        calibration=checkpoint.get("calibration"),
    )

    reference_mask = None
    metrics = None
    if mask_path is not None:
        reference_mask = resize_mask(read_medical_image(mask_path), image_size=image_size)
        label_names = normalize_label_names(checkpoint.get("label_names"), num_classes)
        metrics = summarize_segmentation_metrics(
            pred_mask,
            reference_mask,
            num_classes,
            label_names,
        )

    return {
        "image_path": str(image_path),
        "mask_path": str(mask_path) if mask_path is not None else None,
        "display_image": display_image,
        "pred_mask": pred_mask,
        "overlay": create_overlay(display_image, pred_mask, alpha=alpha),
        "entropy": entropy,
        "entropy_heatmap": entropy_to_heatmap(entropy),
        "report": report,
        "metrics": metrics,
        "reference_mask": reference_mask,
        "alpha": alpha,
        "image_size": image_size,
    }


def _export_result(result: dict[str, Any]) -> Path:
    run_dir = Path("outputs/streamlit_runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale_png(result["display_image"], run_dir / "original.png")
    save_mask_png(result["pred_mask"], run_dir / "predicted_mask.png")
    save_rgb_png(result["overlay"], run_dir / "overlay.png")
    save_rgb_png(result["entropy_heatmap"], run_dir / "entropy_heatmap.png")
    save_prediction_panel(
        result["display_image"],
        result["pred_mask"],
        result["entropy"],
        run_dir / "panel.png",
        reference_mask=result.get("reference_mask"),
        alpha=float(result.get("alpha", 0.45)),
    )

    payload = result["report"].to_dict()
    payload["image"] = result["image_path"]
    payload["mask"] = result["mask_path"]
    payload["image_size"] = result["image_size"]
    if result.get("metrics") is not None:
        payload["metrics"] = result["metrics"]
    with (run_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    return run_dir


def _show_missing_checkpoint_help(checkpoint_path: str) -> None:
    st.warning(f"Checkpoint not found: `{checkpoint_path}`")
    st.markdown(
        """
Generate synthetic data and train the smoke model before running segmentation:

```bash
python scripts/create_synthetic_camus.py --out data/synthetic_camus --patients 12
python -m us_quality.training.train --data-root data/synthetic_camus \
  --out-dir outputs/smoke --epochs 1 --batch-size 2 --image-size 128 \
  --max-patients 12
```
Then rerun the app or click **Load model**.
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Ultrasound Segmentation + Quality Feedback Demo",
        layout="wide",
    )
    st.title("Real-Time Ultrasound Segmentation + Quality Feedback Demo")
    st.caption("CAMUS echocardiography segmentation demo using a lightweight U-Net.")
    st.warning("This demo is for educational/research use only and is not a clinical device.")

    with st.sidebar:
        st.header("Settings")
        checkpoint_path = st.text_input("Checkpoint path", value="outputs/smoke/best_model.pt")
        data_root = st.text_input("Data root", value="data/synthetic_camus")
        metadata = read_checkpoint_metadata(checkpoint_path)
        default_size = int(metadata.get("image_size", 256))
        image_size = st.number_input(
            "Image size",
            min_value=32,
            max_value=1024,
            value=default_size,
            step=32,
        )
        alpha = st.slider("Overlay alpha", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
        cleanup = st.checkbox("Use connected-component cleanup", value=False)
        device_arg = st.selectbox("Device", options=["auto", "cpu", "cuda"], index=0)
        load_clicked = st.button("Load model", type="primary")

    checkpoint_exists = Path(checkpoint_path).exists()
    if not checkpoint_exists:
        _show_missing_checkpoint_help(checkpoint_path)
        return

    if load_clicked or st.session_state.get("loaded_checkpoint") != checkpoint_path:
        with st.spinner("Loading model..."):
            model, checkpoint, device = load_model_resource(checkpoint_path, device_arg)
        st.session_state["loaded_checkpoint"] = checkpoint_path
        st.session_state["model_bundle"] = (model, checkpoint, device)
        st.sidebar.success(f"Loaded on {device}")
    elif "model_bundle" in st.session_state:
        model, checkpoint, device = st.session_state["model_bundle"]
    else:
        with st.spinner("Loading model..."):
            model, checkpoint, device = load_model_resource(checkpoint_path, device_arg)
        st.session_state["loaded_checkpoint"] = checkpoint_path
        st.session_state["model_bundle"] = (model, checkpoint, device)
        st.sidebar.success(f"Loaded on {device}")

    st.subheader("Input")
    input_mode = st.radio("Input source", ["Select example", "Upload image"], horizontal=True)
    selected_image_path: Path | None = None
    selected_mask_path: Path | None = None

    if input_mode == "Select example":
        index_df = load_dataset_index(data_root)
        if index_df.empty:
            st.info("No paired CAMUS-style examples were found under the configured data root.")
        else:
            labels = [_example_label(row) for _, row in index_df.iterrows()]
            selected_label = st.selectbox("Example", labels)
            selected_index = labels.index(selected_label)
            row = index_df.iloc[selected_index]
            selected_image_path = Path(row["image_path"])
            selected_mask_path = Path(row["mask_path"])
    else:
        uploaded_file = st.file_uploader(
            "Upload image",
            type=["png", "jpg", "jpeg", "mhd", "nii", "nii.gz", "gz"],
        )
        if uploaded_file is not None:
            selected_image_path = _save_upload(uploaded_file)
            st.caption(f"Uploaded to `{selected_image_path}`")

    run_clicked = st.button("Run segmentation", disabled=selected_image_path is None)
    if run_clicked and selected_image_path is not None:
        with st.spinner("Running segmentation..."):
            try:
                result = _run_inference(
                    model=model,
                    checkpoint=checkpoint,
                    device=device,
                    image_path=selected_image_path,
                    mask_path=selected_mask_path,
                    image_size=int(image_size),
                    alpha=float(alpha),
                    cleanup=cleanup,
                )
            except Exception as exc:
                st.error(f"Segmentation failed: {exc}")
                return
        st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if result is None:
        return

    report = result["report"]
    st.subheader("Prediction")
    image_cols = st.columns(4)
    image_cols[0].image(result["display_image"], caption="Original image", clamp=True)
    image_cols[1].image(mask_to_rgb(result["pred_mask"]), caption="Predicted mask")
    image_cols[2].image(result["overlay"], caption="Overlay")
    image_cols[3].image(result["entropy_heatmap"], caption="Entropy heatmap")

    st.subheader("Quality Feedback")
    metric_cols = st.columns(6)
    metric_cols[0].metric("Overall feedback", report.overall_label)
    metric_cols[1].metric("Mean confidence", f"{report.mean_confidence:.2f}")
    metric_cols[2].metric("Contrast score", f"{report.contrast_score:.2f}")
    metric_cols[3].metric("Boundary entropy", f"{report.boundary_entropy:.2f}")
    metric_cols[4].metric("Foreground area ratio", f"{report.foreground_area_ratio:.3f}")
    metric_cols[5].metric("Inference time", f"{report.inference_ms:.1f} ms")

    st.dataframe(_feedback_table(report.items), use_container_width=True, hide_index=True)
    st.subheader("Class Areas")
    st.dataframe(
        _area_table(compute_area_ratios(result["pred_mask"])),
        use_container_width=True,
        hide_index=True,
    )

    if result.get("metrics") is not None:
        st.subheader("Ground Truth Metrics")
        st.dataframe(_metrics_table(result["metrics"]), use_container_width=True, hide_index=True)

    if st.button("Export current report"):
        export_path = _export_result(result)
        st.success(f"Saved current report to `{export_path}`")


if __name__ == "__main__":
    main()
