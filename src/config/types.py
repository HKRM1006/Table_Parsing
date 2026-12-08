"""Shared data types exchanged across `src` layers.

All bounding boxes follow `[x1, y1, x2, y2]` in pixel coordinates with an
explicit coordinate `frame` (`"page"` or `"crop"`).
"""

from dataclasses import dataclass, field
from typing import Literal

Frame = Literal["page", "crop"]
StressCondition = Literal[
    "orig",
    "borderless_A",
    "borderless_B",
    "borderless_real",
    "noise",
    "skew_1",
    "skew_2",
    "skew_3",
    "skew_5",
    "combined",
]


@dataclass(frozen=True)
class Box:
    """Detected bounding box in `xyxy` pixel coordinates."""

    bbox: list[float]
    score: float
    class_id: int = 0
    label: str = "table"
    frame: Frame = "page"


@dataclass(frozen=True)
class TextLine:
    """Recognized text line in `xyxy` pixel coordinates."""

    bbox: list[float]
    text: str
    conf: float | None = None
    frame: Frame = "crop"


@dataclass
class Cell:
    """Table cell in grid indices and `xyxy` pixel coordinates."""

    row: int
    col: int
    rowspan: int
    colspan: int
    bbox: list[float]
    text: str = ""
    ocr_conf: float | None = None
    is_header: bool = False
    frame: Frame = "crop"


@dataclass(frozen=True)
class StructureResult:
    """Raw table structure recognition output in `crop` coordinates."""

    n_rows: int
    n_cols: int
    cells: list[dict]
    scores: list[float]
    objects: list[dict] = field(default_factory=list)
    frame: Frame = "crop"


@dataclass
class TableResult:
    """Parsed table result in `page` coordinates."""

    table_bbox: list[float]
    det_score: float
    crop_origin: list[float]
    n_rows: int
    n_cols: int
    cells: list[Cell]
    struct_conf: dict[str, float]
    timings_ms: dict[str, float]
    frame: Frame = "page"


@dataclass
class DiagnosticTableResult(TableResult):
    """Extended table result with crop bounds, OCR lines, and grid diagnostics."""

    crop_bbox: list[float] = field(default_factory=list)
    ocr_lines: list[dict] = field(default_factory=list)
    grid_changes: dict | None = None


@dataclass
class PipelineOutput:
    """Single-page output from `TablePipeline`."""

    tables: list[TableResult]
    html: list[str]
    timings_ms: dict[str, float]
    warnings: list[str]
    markdown: list[str] = field(default_factory=list)


@dataclass
class BatchPipelineOutput:
    """Multi-page output from `TablePipeline`."""

    pages: list[PipelineOutput]
    timings_ms: dict[str, float]
