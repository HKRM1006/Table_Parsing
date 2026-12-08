"""Training-free postprocessing techniques: CBR, OEF, WGR, WBT, CLSA, PP-AHR, and OCR assign."""

from .assign import assign_lines
from .cbr import cbr, refine
from .clsa import CLSAConfig, assign_lines_clsa, clsa
from .oef import fuse, oef
from .pp_ahr import PPAHRConfig, estimate_noise_mad, preprocess_for_tsr, select_max_size
from .wbt import WBTConfig, trim_box_wbt, wbt
from .wgr import gaps, refine_grid, wgr

__all__ = [
    "CLSAConfig",
    "PPAHRConfig",
    "WBTConfig",
    "assign_lines",
    "assign_lines_clsa",
    "cbr",
    "clsa",
    "estimate_noise_mad",
    "fuse",
    "gaps",
    "oef",
    "preprocess_for_tsr",
    "refine",
    "refine_grid",
    "select_max_size",
    "trim_box_wbt",
    "wbt",
    "wgr",
]
