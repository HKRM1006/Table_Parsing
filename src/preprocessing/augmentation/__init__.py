"""Deterministic synthetic augmentations and stress transforms."""

from .geometry import project_box, rotate
from .line_removal import Inpaint, LineMode, remove_lines
from .pipeline import LINE_MODES, Preset, augment, augmentation_seed
from .scan_noise import PROBABILITIES, jpeg, scan_noise
from .stress import ANGLES, Stress, apply_stress, project_reference

__all__ = [
    "ANGLES",
    "LINE_MODES",
    "PROBABILITIES",
    "Inpaint",
    "LineMode",
    "Preset",
    "Stress",
    "apply_stress",
    "augment",
    "augmentation_seed",
    "jpeg",
    "project_box",
    "project_reference",
    "remove_lines",
    "rotate",
    "scan_noise",
]
