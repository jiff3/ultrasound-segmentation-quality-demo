"""Discovery utilities for CAMUS-style image and mask pairs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from us_quality.constants import PHASES, VIEWS
from us_quality.data.io import (
    SUPPORTED_IMAGE_EXTENSIONS,
    get_image_extension,
    strip_image_extension,
)

DISCOVERY_COLUMNS = [
    "patient_id",
    "view",
    "phase",
    "image_path",
    "mask_path",
    "image_ext",
    "mask_ext",
]

_SAMPLE_RE = re.compile(
    rf"^(?P<patient_id>.+)_(?P<view>{'|'.join(VIEWS)})_(?P<phase>{'|'.join(PHASES)})$",
    re.IGNORECASE,
)


def _is_supported_file(path: Path) -> bool:
    return path.is_file() and get_image_extension(path) in SUPPORTED_IMAGE_EXTENSIONS


def _parse_sample_name(name_without_extension: str) -> tuple[str, str, str] | None:
    match = _SAMPLE_RE.match(name_without_extension)
    if match is None:
        return None
    return (
        match.group("patient_id"),
        match.group("view").upper(),
        match.group("phase").upper(),
    )


def _sort_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
    view_order = {view: index for index, view in enumerate(VIEWS)}
    phase_order = {phase: index for index, phase in enumerate(PHASES)}
    return (
        str(row["patient_id"]),
        view_order.get(str(row["view"]), len(view_order)),
        phase_order.get(str(row["phase"]), len(phase_order)),
        str(row["image_path"]),
    )


def discover_camus_samples(data_root: str | Path, max_patients: int | None = None) -> pd.DataFrame:
    """Find paired CAMUS image and ground-truth mask files below ``data_root``.

    The expected naming pattern is ``patientXXXX_VIEW_PHASE.ext`` for images and
    ``patientXXXX_VIEW_PHASE_gt.ext`` for masks. Both NIfTI and MHD layouts are
    supported, along with ordinary image files for tests and exported examples.
    """
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(
            f"CAMUS data root does not exist: {data_root}. "
            "Provide a valid CAMUS directory or generate synthetic data first."
        )
    if not data_root.is_dir():
        raise NotADirectoryError(f"CAMUS data root is not a directory: {data_root}")

    rows: list[dict[str, str]] = []
    for mask_path in sorted(data_root.rglob("*")):
        if not _is_supported_file(mask_path):
            continue

        mask_base, mask_ext = strip_image_extension(mask_path)
        if not mask_base.lower().endswith("_gt"):
            continue

        image_base = mask_base[:-3]
        parsed = _parse_sample_name(image_base)
        if parsed is None:
            continue

        image_path = mask_path.with_name(f"{image_base}{mask_ext}")
        if not image_path.exists():
            continue

        patient_id, view, phase = parsed
        rows.append(
            {
                "patient_id": patient_id,
                "view": view,
                "phase": phase,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "image_ext": get_image_extension(image_path),
                "mask_ext": mask_ext,
            }
        )

    rows = sorted(rows, key=_sort_key)
    if max_patients is not None:
        if max_patients < 1:
            raise ValueError(f"max_patients must be >= 1 when provided, got {max_patients}.")
        selected_patients = {row["patient_id"] for row in rows}
        selected_patients = set(sorted(selected_patients)[:max_patients])
        rows = [row for row in rows if row["patient_id"] in selected_patients]

    return pd.DataFrame(rows, columns=DISCOVERY_COLUMNS)
