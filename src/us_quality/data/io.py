"""Medical image and image-file I/O utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS = (".mhd", ".nii", ".nii.gz", ".png", ".jpg", ".jpeg")


def get_image_extension(path: str | Path) -> str:
    """Return a normalized extension, preserving the compound .nii.gz suffix."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def strip_image_extension(path: str | Path) -> tuple[str, str]:
    """Return the filename without a supported image extension and the extension."""
    path = Path(path)
    extension = get_image_extension(path)
    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension for {path}. "
            f"Supported extensions: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    return path.name[: -len(extension)], extension


def _squeeze_to_2d(array: np.ndarray, source: str | Path) -> np.ndarray:
    """Squeeze singleton dimensions and select the middle slice if a volume remains."""
    squeezed = np.squeeze(np.asarray(array))
    if squeezed.ndim == 2:
        return squeezed
    if squeezed.ndim == 3:
        middle = squeezed.shape[0] // 2
        sliced = np.squeeze(squeezed[middle])
        if sliced.ndim == 2:
            return sliced
    raise ValueError(
        f"Expected {source} to resolve to a 2D image after squeezing or middle-slice "
        f"selection, but got shape {squeezed.shape}."
    )


def _read_with_simpleitk(path: Path) -> np.ndarray:
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(image)


def _read_with_nibabel(path: Path) -> np.ndarray:
    import nibabel as nib

    image = nib.load(str(path))
    return np.asarray(image.get_fdata())


def read_medical_image(path: str | Path) -> np.ndarray:
    """Read a supported image file and return a 2D NumPy array.

    Medical files are read with SimpleITK first. If a non-singleton 3D volume remains,
    the middle slice along the first axis is returned.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    extension = get_image_extension(path)
    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension for {path}. "
            f"Supported extensions: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    if extension in {".mhd", ".nii", ".nii.gz"}:
        try:
            array = _read_with_simpleitk(path)
        except Exception:
            if extension not in {".nii", ".nii.gz"}:
                raise
            array = _read_with_nibabel(path)
        return _squeeze_to_2d(array, path)

    with Image.open(path) as image:
        grayscale = image.convert("L")
        return _squeeze_to_2d(np.asarray(grayscale), path)


def _to_uint8_image(image: np.ndarray) -> np.ndarray:
    array = _squeeze_to_2d(np.asarray(image), "array")
    if np.issubdtype(array.dtype, np.floating):
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            return np.zeros(array.shape, dtype=np.uint8)
        low = float(finite.min())
        high = float(finite.max())
        if high <= low:
            return np.zeros(array.shape, dtype=np.uint8)
        scaled = (np.nan_to_num(array, nan=low) - low) / (high - low)
        return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return np.clip(array, 0, 255).astype(np.uint8)


def save_mask_png(mask: np.ndarray, out_path: str | Path) -> None:
    """Save an integer mask as an 8-bit PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    array = _squeeze_to_2d(np.asarray(mask), "mask")
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L").save(out_path)


def save_image_png(image: np.ndarray, out_path: str | Path) -> None:
    """Save a grayscale image as an 8-bit PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8_image(np.asarray(image)), mode="L").save(out_path)
