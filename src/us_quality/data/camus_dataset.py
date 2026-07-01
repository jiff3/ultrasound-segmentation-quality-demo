"""PyTorch dataset for CAMUS-style segmentation samples."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from us_quality.data.io import read_medical_image
from us_quality.data.preprocessing import preprocess_image_and_mask


class CAMUSDataset(Dataset[dict[str, Any]]):
    """Dataset backed by the DataFrame returned by ``discover_camus_samples``."""

    required_columns = {
        "patient_id",
        "view",
        "phase",
        "image_path",
        "mask_path",
    }

    def __init__(
        self,
        index_df: pd.DataFrame,
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        missing_columns = self.required_columns.difference(index_df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"CAMUSDataset index is missing required columns: {missing}")
        self.index_df = index_df.reset_index(drop=True).copy()
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.index_df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.index_df.iloc[index]
        image_path = Path(str(row["image_path"]))
        mask_path = Path(str(row["mask_path"]))
        image = read_medical_image(image_path)
        mask = read_medical_image(mask_path)

        if self.augment:
            image, mask = self._augment_pair(image, mask)

        image_tensor, mask_tensor = preprocess_image_and_mask(image, mask, self.image_size)
        return {
            "image": image_tensor.to(dtype=torch.float32),
            "mask": mask_tensor.to(dtype=torch.long),
            "patient_id": str(row["patient_id"]),
            "view": str(row["view"]),
            "phase": str(row["phase"]),
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }

    @staticmethod
    def _augment_pair(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        augmented_image = np.asarray(image)
        augmented_mask = np.asarray(mask)

        if random.random() < 0.5:
            augmented_image = np.fliplr(augmented_image)
            augmented_mask = np.fliplr(augmented_mask)

        if random.random() < 0.5:
            angle = random.uniform(-10.0, 10.0)
            augmented_image = ndimage.rotate(
                augmented_image,
                angle,
                reshape=False,
                order=1,
                mode="nearest",
            )
            augmented_mask = ndimage.rotate(
                augmented_mask,
                angle,
                reshape=False,
                order=0,
                mode="nearest",
            )

        return augmented_image, augmented_mask
