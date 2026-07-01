"""Patient-level split utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_patient_split(df: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """Add a train/val split column without splitting any patient across splits."""
    if "patient_id" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'patient_id' column.")
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}.")

    result = df.copy()
    patient_ids = np.array(sorted(result["patient_id"].astype(str).unique()))
    if patient_ids.size == 0:
        result["split"] = pd.Series(dtype="object")
        return result

    rng = np.random.default_rng(seed)
    shuffled_patients = patient_ids.copy()
    rng.shuffle(shuffled_patients)

    if val_fraction == 0.0:
        n_val = 0
    elif val_fraction == 1.0:
        n_val = len(shuffled_patients)
    else:
        n_val = max(1, int(np.ceil(len(shuffled_patients) * val_fraction)))
        if len(shuffled_patients) > 1:
            n_val = min(n_val, len(shuffled_patients) - 1)

    val_patients = set(shuffled_patients[:n_val])
    result["split"] = result["patient_id"].astype(str).map(
        lambda patient_id: "val" if patient_id in val_patients else "train"
    )
    return result
