from pathlib import Path

import numpy as np
import torch

from us_quality.data.io import read_medical_image, save_image_png, save_mask_png
from us_quality.data.preprocessing import (
    preprocess_image_and_mask,
    preprocess_image_only,
    resize_mask,
    robust_normalize,
)


def test_robust_normalize_clips_and_scales_to_unit_range() -> None:
    image = np.linspace(0, 100, 100, dtype=np.float32).reshape(10, 10)
    image[0, 0] = -1000
    image[-1, -1] = 1000

    normalized = robust_normalize(image)

    assert normalized.dtype == np.float32
    assert normalized.shape == (10, 10)
    assert float(normalized.min()) >= 0.0
    assert float(normalized.max()) <= 1.0


def test_preprocess_image_and_mask_returns_expected_tensors_and_preserves_labels() -> None:
    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    mask = np.array(
        [
            [0, 0, 1, 1],
            [0, 2, 2, 1],
            [3, 3, 2, 1],
            [3, 0, 0, 0],
        ],
        dtype=np.uint8,
    )

    image_tensor, mask_tensor = preprocess_image_and_mask(image, mask, image_size=32)

    assert image_tensor.shape == (1, 32, 32)
    assert mask_tensor.shape == (32, 32)
    assert image_tensor.dtype == torch.float32
    assert mask_tensor.dtype == torch.int64
    assert set(torch.unique(mask_tensor).tolist()).issubset({0, 1, 2, 3})


def test_preprocess_image_only_returns_single_channel_tensor() -> None:
    image = np.ones((1, 12, 16), dtype=np.float32)

    image_tensor = preprocess_image_only(image, image_size=(20, 24))

    assert image_tensor.shape == (1, 20, 24)
    assert image_tensor.dtype == torch.float32


def test_resize_mask_uses_nearest_neighbor_labels() -> None:
    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)

    resized = resize_mask(mask, image_size=17)

    assert resized.shape == (17, 17)
    assert resized.dtype == np.int64
    assert set(np.unique(resized)).issubset({0, 1, 2, 3})


def test_png_io_round_trip_returns_2d_arrays(tmp_path: Path) -> None:
    image = np.linspace(0, 1, 25, dtype=np.float32).reshape(5, 5)
    mask = np.array([[0, 1, 2], [3, 0, 1], [2, 3, 0]], dtype=np.uint8)
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"

    save_image_png(image, image_path)
    save_mask_png(mask, mask_path)

    loaded_image = read_medical_image(image_path)
    loaded_mask = read_medical_image(mask_path)

    assert loaded_image.shape == (5, 5)
    assert loaded_mask.shape == (3, 3)
    assert loaded_image.dtype == np.uint8
    assert loaded_mask.dtype == np.uint8
