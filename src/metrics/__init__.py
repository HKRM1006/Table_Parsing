"""Pure evaluation metrics for TD, TSR, OCR, and end-to-end table parsing."""

from .aggregate import LAYER_METRICS, aggregate, clean_records, metric_observations
from .attribution import COMBINATIONS, STAGES, attribute, combination, shapley
from .cell_iou import bbox_iou, cell_iou, match_boxes, match_cells
from .comparisons import Contrast, StressContrast, family_results, stress_bootstrap
from .det_metrics import DetectionRecord, GroundTruthRecord, map50, map_at_thresholds
from .html_utils import normalize_for_teds
from .ocr_metrics import ocr_metrics
from .stats import bootstrap_ci, cluster_weights, holm, paired_bootstrap
from .td_content import content_metrics, median_text_height, page_content
from .teds import teds

__all__ = [
    "COMBINATIONS",
    "LAYER_METRICS",
    "STAGES",
    "Contrast",
    "DetectionRecord",
    "GroundTruthRecord",
    "StressContrast",
    "aggregate",
    "attribute",
    "bbox_iou",
    "bootstrap_ci",
    "cell_iou",
    "clean_records",
    "cluster_weights",
    "combination",
    "content_metrics",
    "family_results",
    "holm",
    "map50",
    "map_at_thresholds",
    "match_boxes",
    "match_cells",
    "median_text_height",
    "metric_observations",
    "normalize_for_teds",
    "ocr_metrics",
    "page_content",
    "paired_bootstrap",
    "shapley",
    "stress_bootstrap",
    "teds",
]
