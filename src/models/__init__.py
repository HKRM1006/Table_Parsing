"""Model wrappers for Table Detection (`td`), Structure Recognition (`tsr`), and OCR (`ocr`)."""

from .ocr import (
    TEXT_DETECTION_MODEL,
    TEXT_RECOGNITION_MODEL,
    OCRCache,
    PaddleOCRBackend,
)
from .td import (
    FasterRCNNDetector,
    TATRDetector,
    TDModel,
    YOLOTableDetector,
    build_td_model,
)
from .tsr import (
    CLASS_THRESHOLDS,
    TATR,
    TATRTSR,
    DeformableDETRTSR,
    TSRModel,
    build_tsr_model,
    postprocess,
)

__all__ = [
    "CLASS_THRESHOLDS",
    "TATR",
    "TATRTSR",
    "TEXT_DETECTION_MODEL",
    "TEXT_RECOGNITION_MODEL",
    "DeformableDETRTSR",
    "FasterRCNNDetector",
    "OCRCache",
    "PaddleOCRBackend",
    "TATRDetector",
    "TDModel",
    "TSRModel",
    "YOLOTableDetector",
    "build_td_model",
    "build_tsr_model",
    "postprocess",
]
