from pathlib import Path

import pandas as pd

from us_quality.data.discover import discover_camus_samples
from us_quality.data.splits import add_patient_split


def _touch_pair(root: Path, layout: str, patient_id: str, view: str, phase: str, ext: str) -> None:
    patient_dir = root / layout / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    (patient_dir / f"{patient_id}_{view}_{phase}{ext}").touch()
    (patient_dir / f"{patient_id}_{view}_{phase}_gt{ext}").touch()


def test_discover_camus_samples_pairs_nifti_and_mhd_layouts(tmp_path: Path) -> None:
    for view in ("2CH", "4CH"):
        for phase in ("ED", "ES"):
            _touch_pair(tmp_path, "database_nifti", "patient0001", view, phase, ".nii.gz")
    _touch_pair(tmp_path, "database_mhd", "patient0002", "2CH", "ED", ".mhd")

    unpaired_dir = tmp_path / "database_nifti" / "patient0003"
    unpaired_dir.mkdir(parents=True)
    (unpaired_dir / "patient0003_2CH_ED.nii.gz").touch()

    samples = discover_camus_samples(tmp_path)

    assert list(samples.columns) == [
        "patient_id",
        "view",
        "phase",
        "image_path",
        "mask_path",
        "image_ext",
        "mask_ext",
    ]
    assert len(samples) == 5
    assert samples.iloc[0]["patient_id"] == "patient0001"
    assert samples.iloc[0]["view"] == "2CH"
    assert samples.iloc[0]["phase"] == "ED"
    assert samples.iloc[0]["image_path"].endswith("patient0001_2CH_ED.nii.gz")
    assert samples.iloc[0]["mask_path"].endswith("patient0001_2CH_ED_gt.nii.gz")
    assert set(samples["image_ext"]) == {".nii.gz", ".mhd"}
    assert "patient0003" not in set(samples["patient_id"])


def test_discover_camus_samples_respects_max_patients(tmp_path: Path) -> None:
    _touch_pair(tmp_path, "database_nifti", "patient0001", "2CH", "ED", ".nii.gz")
    _touch_pair(tmp_path, "database_nifti", "patient0002", "2CH", "ED", ".nii.gz")

    samples = discover_camus_samples(tmp_path, max_patients=1)

    assert set(samples["patient_id"]) == {"patient0001"}


def test_add_patient_split_has_no_patient_leakage() -> None:
    df = pd.DataFrame(
        {
            "patient_id": [
                "patient0001",
                "patient0001",
                "patient0002",
                "patient0002",
                "patient0003",
            ],
            "view": ["2CH", "4CH", "2CH", "4CH", "2CH"],
        }
    )

    split_df = add_patient_split(df, val_fraction=0.4, seed=7)

    assert set(split_df["split"]) == {"train", "val"}
    split_counts = split_df.groupby("patient_id")["split"].nunique()
    assert split_counts.max() == 1
