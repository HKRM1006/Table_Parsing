"""Preprocessing: cropping, deskew, PubTables-1M loading, manifests, and augmentation."""

from .augmentation import (
    apply_stress,
    augment,
    augmentation_seed,
    jpeg,
    project_box,
    project_reference,
    remove_lines,
    rotate,
    scan_noise,
)
from .crop import Crop, bbox_area, crop_table, intersect_bbox, to_crop, to_page
from .deskew import deskew, estimate_skew
from .manifest import build_manifest, read_manifest
from .pubtables import (
    GroundTruthTable,
    ObjectAnnotation,
    PageSample,
    StructureSample,
    Word,
    load_structure_sample,
    parse_voc,
    read_words,
)

__all__ = [
    "Crop",
    "GroundTruthTable",
    "ObjectAnnotation",
    "PageSample",
    "StructureSample",
    "Word",
    "apply_stress",
    "augment",
    "augmentation_seed",
    "bbox_area",
    "build_manifest",
    "crop_table",
    "deskew",
    "estimate_skew",
    "intersect_bbox",
    "jpeg",
    "load_structure_sample",
    "parse_voc",
    "project_box",
    "project_reference",
    "read_manifest",
    "read_words",
    "remove_lines",
    "rotate",
    "scan_noise",
    "to_crop",
    "to_page",
]
