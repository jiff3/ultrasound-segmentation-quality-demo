"""Shared constants for CAMUS segmentation labels and defaults."""

from __future__ import annotations

LABEL_NAMES: dict[int, str] = {
    0: "background",
    1: "lv_cavity",
    2: "lv_myocardium",
    3: "left_atrium",
}

CLASS_NAMES = LABEL_NAMES
NUM_CLASSES = 4
VIEWS = ["2CH", "4CH"]
PHASES = ["ED", "ES"]
DEFAULT_IMAGE_SIZE = 256
