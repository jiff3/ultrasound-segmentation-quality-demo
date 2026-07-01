"""Create a tiny synthetic CAMUS-like dataset for tests and smoke runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from us_quality.constants import PHASES, VIEWS


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        description="Generate a synthetic CAMUS-like echocardiography dataset."
    )
    parser.add_argument("--out", required=True, help="Output dataset root.")
    parser.add_argument("--patients", type=int, default=12, help="Number of synthetic patients.")
    parser.add_argument("--height", type=int, default=256, help="Image height in pixels.")
    parser.add_argument("--width", type=int, default=256, help="Image width in pixels.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def _rotated_ellipse_mask(
    height: int,
    width: int,
    center_y: float,
    center_x: float,
    radius_y: float,
    radius_x: float,
    angle_rad: float,
) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width]
    y = yy - center_y
    x = xx - center_x
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    rotated_x = x * cos_a + y * sin_a
    rotated_y = -x * sin_a + y * cos_a
    return (rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2 <= 1.0


def _sector_mask(height: int, width: int, view: str) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width]
    apex_y = -0.08 * height
    apex_x = width * (0.50 if view == "2CH" else 0.48)
    dx = xx - apex_x
    dy = yy - apex_y
    angle = np.arctan2(dx, dy)
    radius = np.sqrt(dx**2 + dy**2)
    angle_limit = np.deg2rad(39 if view == "2CH" else 45)
    max_radius = height * 1.15
    return (np.abs(angle) <= angle_limit) & (radius <= max_radius)


def _make_mask(
    rng: np.random.Generator,
    height: int,
    width: int,
    view: str,
    phase: str,
) -> np.ndarray:
    phase_scale = 1.0 if phase == "ED" else rng.uniform(0.68, 0.80)
    view_shift = -0.03 if view == "2CH" else 0.03
    center_x = width * (0.50 + view_shift + rng.normal(0.0, 0.025))
    center_y = height * (0.60 + rng.normal(0.0, 0.025))
    radius_x = width * rng.uniform(0.105, 0.145) * phase_scale
    radius_y = height * rng.uniform(0.175, 0.230) * phase_scale
    angle = rng.normal(-0.08 if view == "2CH" else 0.08, 0.08)

    inner_lv = _rotated_ellipse_mask(
        height,
        width,
        center_y,
        center_x,
        radius_y,
        radius_x,
        angle,
    )
    outer_lv = _rotated_ellipse_mask(
        height,
        width,
        center_y,
        center_x,
        radius_y * rng.uniform(1.25, 1.42),
        radius_x * rng.uniform(1.25, 1.40),
        angle,
    )

    atrium_y = center_y - radius_y * rng.uniform(1.20, 1.45)
    atrium_x = center_x + width * rng.uniform(-0.035, 0.035)
    atrium = _rotated_ellipse_mask(
        height,
        width,
        atrium_y,
        atrium_x,
        radius_y * rng.uniform(0.45, 0.60),
        radius_x * rng.uniform(0.80, 1.05),
        angle + rng.normal(0.0, 0.06),
    )

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[outer_lv & ~inner_lv] = 2
    mask[inner_lv] = 1
    mask[atrium] = 3
    return mask


def _make_ultrasound_image(
    rng: np.random.Generator,
    mask: np.ndarray,
    view: str,
) -> np.ndarray:
    height, width = mask.shape
    fan = _sector_mask(height, width, view)
    yy, xx = np.mgrid[:height, :width]
    center_y = height * 0.52
    center_x = width * 0.50
    radial = np.sqrt(((yy - center_y) / height) ** 2 + ((xx - center_x) / width) ** 2)
    vignette = np.clip(1.05 - 1.55 * radial, 0.18, 1.0)

    background = rng.normal(0.025, 0.010, size=(height, width))
    speckle = rng.rayleigh(scale=0.18, size=(height, width))
    image = background + fan * (0.12 + 0.32 * speckle) * vignette

    lv = mask == 1
    myocardium = mask == 2
    atrium = mask == 3
    cavity_blur = ndimage.gaussian_filter(lv.astype(np.float32), sigma=2.2)
    atrium_blur = ndimage.gaussian_filter(atrium.astype(np.float32), sigma=2.0)
    myocardium_blur = ndimage.gaussian_filter(myocardium.astype(np.float32), sigma=1.5)
    myocardium_edge = ndimage.gaussian_gradient_magnitude(myocardium.astype(np.float32), sigma=1.1)

    image -= 0.10 * cavity_blur
    image -= 0.07 * atrium_blur
    image += 0.42 * myocardium_blur
    image += 0.20 * myocardium_edge

    shadow = np.clip((yy / max(height - 1, 1)) ** 1.8, 0.0, 1.0)
    image *= 1.0 - 0.18 * shadow
    image += rng.normal(0.0, 0.025, size=(height, width))
    image = ndimage.gaussian_filter(image, sigma=0.65)
    image = np.where(fan, image, image * 0.15)
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).astype(np.float32)


def _write_nifti(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(np.asarray(array))
    image.SetSpacing((1.0, 1.0))
    sitk.WriteImage(image, str(path))


def generate_synthetic_camus(
    out: str | Path,
    patients: int = 12,
    height: int = 256,
    width: int = 256,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a CAMUS-like dataset and return the preview index."""
    if patients < 1:
        raise ValueError(f"patients must be >= 1, got {patients}.")
    if height < 32 or width < 32:
        raise ValueError(f"height and width must be at least 32 pixels, got {height}x{width}.")

    out_path = Path(out)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, str | int]] = []

    for patient_number in range(1, patients + 1):
        patient_id = f"patient{patient_number:04d}"
        patient_dir = out_path / "database_nifti" / patient_id
        for view in VIEWS:
            for phase in PHASES:
                mask = _make_mask(rng, height, width, view, phase)
                image = _make_ultrasound_image(rng, mask, view)

                stem = f"{patient_id}_{view}_{phase}"
                image_path = patient_dir / f"{stem}.nii.gz"
                mask_path = patient_dir / f"{stem}_gt.nii.gz"
                _write_nifti(image, image_path)
                _write_nifti(mask, mask_path)

                rows.append(
                    {
                        "patient_id": patient_id,
                        "view": view,
                        "phase": phase,
                        "image_path": str(image_path),
                        "mask_path": str(mask_path),
                        "height": height,
                        "width": width,
                    }
                )

    index = pd.DataFrame(rows)
    preview_path = out_path / "index_preview.csv"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(preview_path, index=False)
    return index


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    index = generate_synthetic_camus(
        out=args.out,
        patients=args.patients,
        height=args.height,
        width=args.width,
        seed=args.seed,
    )
    root = Path(args.out)
    print("Created synthetic CAMUS-like dataset")
    print(f"Patients: {args.patients}")
    print(f"Samples: {len(index)}")
    print(f"Root: {root}")
    print(f"Index preview: {root / 'index_preview.csv'}")


if __name__ == "__main__":
    main()
