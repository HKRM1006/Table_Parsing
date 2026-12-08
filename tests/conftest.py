"""Pytest configuration for isolated local runs."""

import os
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / "outputs_tmp" / "yolo_cfg"),
)
