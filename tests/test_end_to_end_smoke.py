from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.create_synthetic_camus import generate_synthetic_camus
from us_quality.data.discover import discover_camus_samples
from us_quality.data.io import read_medical_image


def _run_command(command: list[str], repo_root: Path) -> None:
    env = os.environ.copy()
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        src_path + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src_path
    )
    completed = subprocess.run(
        command,
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"Command failed: {' '.join(command)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_end_to_end_smoke_pipeline_uses_temporary_data(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "synthetic_camus"
    train_out = tmp_path / "outputs" / "smoke"
    pred_out = tmp_path / "outputs" / "predict_smoke"

    index = generate_synthetic_camus(data_root, patients=4, height=64, width=64, seed=123)
    expected_image = data_root / "database_nifti" / "patient0001" / "patient0001_2CH_ED.nii.gz"
    expected_mask = data_root / "database_nifti" / "patient0001" / "patient0001_2CH_ED_gt.nii.gz"

    preview = pd.read_csv(data_root / "index_preview.csv")
    samples = discover_camus_samples(data_root)
    image = read_medical_image(expected_image)
    mask = read_medical_image(expected_mask)

    assert len(index) == 16
    assert len(preview) == 16
    assert len(samples) == 16
    assert image.shape == (64, 64)
    assert mask.shape == (64, 64)
    assert set(mask.ravel().astype(int)).issubset({0, 1, 2, 3})

    _run_command(
        [
            sys.executable,
            "-m",
            "us_quality.training.train",
            "--data-root",
            str(data_root),
            "--out-dir",
            str(train_out),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--image-size",
            "64",
            "--max-patients",
            "4",
            "--base-channels",
            "4",
            "--device",
            "cpu",
        ],
        repo_root,
    )
    assert (train_out / "best_model.pt").exists()
    assert (train_out / "metrics.csv").exists()

    _run_command(
        [
            sys.executable,
            "-m",
            "us_quality.training.evaluate",
            "--checkpoint",
            str(train_out / "best_model.pt"),
            "--data-root",
            str(data_root),
            "--image-size",
            "64",
            "--batch-size",
            "2",
        ],
        repo_root,
    )
    assert (train_out / "evaluation" / "evaluation_metrics.json").exists()

    _run_command(
        [
            sys.executable,
            "-m",
            "us_quality.inference.predict",
            "--checkpoint",
            str(train_out / "best_model.pt"),
            "--image",
            str(expected_image),
            "--mask",
            str(expected_mask),
            "--out-dir",
            str(pred_out),
        ],
        repo_root,
    )
    assert (pred_out / "report.json").exists()
    assert (pred_out / "overlay.png").exists()
