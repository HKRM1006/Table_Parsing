"""Final locked end-to-end Table Parsing pipeline (TD -> crop -> TSR -> OCR -> assign -> HTML/MD)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import TypeVar

import numpy as np
import torch

from src.config import (
    BatchPipelineOutput,
    Box,
    Cell,
    DiagnosticTableResult,
    EvalConfig,
    PipelineOutput,
    StructureResult,
    TextLine,
    load_config,
)
from src.metrics import match_boxes
from src.models import (
    CLASS_THRESHOLDS,
    TEXT_DETECTION_MODEL,
    TEXT_RECOGNITION_MODEL,
    OCRCache,
    PaddleOCRBackend,
    TDModel,
    TSRModel,
    build_td_model,
    build_tsr_model,
    postprocess,
)
from src.postprocess import (
    CLSAConfig,
    WBTConfig,
    assign_lines,
    cbr,
    clsa,
    oef,
    wbt,
    wgr,
)
from src.preprocessing import (
    Crop,
    GroundTruthTable,
    PageSample,
    StructureSample,
    Word,
    bbox_area,
    crop_table,
    intersect_bbox,
    to_crop,
    to_page,
)
from src.reconstruction import cells_to_html, cells_to_markdown

_T = TypeVar("_T")
MAX_BATCH_SIZE = 16


@dataclass
class _TableWork:
    page: int
    detection: Box
    crop: Crop
    tsr_ms: float = 0.0
    ocr_ms: float = 0.0
    prediction: StructureResult | None = None
    cells: list[Cell] = field(default_factory=list)
    truth: GroundTruthTable | None = None
    ocr_lines: list[dict] = field(default_factory=list)
    grid_changes: dict | None = None


class TablePipeline:
    """Single canonical end-to-end pipeline driven by `EvalConfig` from `src.config`."""

    def __init__(self, cfg: EvalConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        if not 1 <= self.cfg.batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"Batch size must be between 1 and {MAX_BATCH_SIZE}")
        if self.cfg.ocr_mode not in {"crop_assign", "cell_rec"}:
            raise ValueError(f"Unsupported OCR mode: {self.cfg.ocr_mode}")

        self.detector: TDModel | None = None
        self.structure: TSRModel | None = None
        self.ocr: PaddleOCRBackend | None = None
        self.ocr_rec_batch_size = (
            self.cfg.batch_size
            if self.cfg.ocr_rec_batch_size is None
            else self.cfg.ocr_rec_batch_size
        )
        if self.ocr_rec_batch_size < 1:
            raise ValueError("OCR recognition batch size must be positive")
        self.ocr_cache: OCRCache | None = None
        if self.cfg.ocr_cache_root is not None:
            if self.cfg.ocr_mode != "crop_assign":
                raise ValueError("OCR cache requires crop_assign mode")
            self.ocr_cache = OCRCache(
                self.cfg.ocr_cache_root,
                self.cfg.ocr_device,
                self.cfg.ocr_lang,
                self.ocr_rec_batch_size,
            )

    @property
    def ocr_models(self) -> dict[str, str]:
        return {
            "detection": TEXT_DETECTION_MODEL,
            "recognition": TEXT_RECOGNITION_MODEL,
        }

    def run(self, image: np.ndarray) -> PipelineOutput:
        return self.run_batch([image]).pages[0]

    def prepare(self) -> None:
        self._load_detector()
        self._load_structure()
        self._get_ocr(self.cfg.ocr_mode == "cell_rec", {"init": 0.0})

    def close(self) -> None:
        release_cuda = self.cfg.device.startswith("cuda") and (
            self.detector is not None or self.structure is not None
        )
        if self.ocr is not None:
            self.ocr.close()
        self.ocr = None
        self.detector = None
        self.structure = None
        if release_cuda:
            torch.cuda.empty_cache()

    def run_batch(self, images: list[np.ndarray]) -> BatchPipelineOutput:
        """Process pages in order, using at most `batch_size` inputs per model call."""
        return self._run_batch(images, [None] * len(images), "pred", "pred", "pred")

    def run_oracle(
        self,
        sample: StructureSample | PageSample,
        td: str = "pred",
        tsr: str = "pred",
        ocr: str = "pred",
    ) -> PipelineOutput:
        return self.run_oracle_batch([sample], td, tsr, ocr).pages[0]

    def run_oracle_batch(
        self,
        samples: list[StructureSample | PageSample],
        td: str = "pred",
        tsr: str = "pred",
        ocr: str = "pred",
    ) -> BatchPipelineOutput:
        return self._run_batch(
            [sample.image for sample in samples], list(samples), td, tsr, ocr
        )

    def detect_batch(self, images: list[np.ndarray]) -> list[list[Box]]:
        if not images:
            return []
        self._load_detector()
        assert self.detector is not None
        return [
            result for batch in self._batches(images) for result in self._detect(batch)
        ]

    def _detect(self, images: list[np.ndarray]) -> list[list[Box]]:
        assert self.detector is not None
        if self.cfg.td_fusion is None:
            results = self.detector.predict_batch(images)
        else:
            options = self.cfg.td_fusion.copy()
            scales = options.pop("scales")
            if not scales:
                raise ValueError("Fusion requires at least one scale")
            outputs = [
                self.detector.predict_batch(images, imgsz=size) for size in scales
            ]
            results = [
                oef(list(boxes), (image.shape[1], image.shape[0]), **options)
                for image, *boxes in zip(images, *outputs, strict=True)
            ]
        if self.cfg.td_refine is not None:
            results = [
                [cbr(image, box, **self.cfg.td_refine) for box in boxes]
                for image, boxes in zip(images, results, strict=True)
            ]
        if self.cfg.td_wbt is not None:
            wbt_cfg = WBTConfig(**self.cfg.td_wbt)
            results = [
                [wbt(image, box, wbt_cfg)[0] for box in boxes]
                for image, boxes in zip(images, results, strict=True)
            ]
        return results

    def _load_detector(self) -> None:
        if self.detector is None:
            self.detector = build_td_model(
                self.cfg.td_arch,
                self.cfg.td_weights,
                device=self.cfg.device,
                conf=self.cfg.td_conf,
                iou=self.cfg.td_iou,
                imgsz=self.cfg.td_imgsz,
                raw_cache_root=self.cfg.td_raw_cache_root,
            )

    def _load_structure(self) -> None:
        if self.structure is None:
            self.structure = build_tsr_model(
                self.cfg.tsr_arch,
                self.cfg.tsr_checkpoint,
                device=self.cfg.device,
                thresholds=self.cfg.tsr_thresholds,
                raw_cache_root=self.cfg.tsr_raw_cache_root,
                max_size=self.cfg.tsr_max_size,
            )

    def _get_ocr(self, cell_rec: bool, times: dict[str, float]) -> PaddleOCRBackend:
        if self.ocr is None:
            start = perf_counter()
            self.ocr = PaddleOCRBackend(
                self.cfg.ocr_device,
                self.cfg.ocr_lang,
                batch_size=self.ocr_rec_batch_size,
            )
            self.ocr.prepare(cell_rec)
            times["init"] += _elapsed(start)
        return self.ocr

    def _run_batch(
        self,
        images: list[np.ndarray],
        samples: list[StructureSample | PageSample | None],
        td: str,
        tsr: str,
        ocr: str,
    ) -> BatchPipelineOutput:
        if {td, tsr, ocr} - {"gt", "pred"}:
            raise ValueError("Oracle modes must be gt or pred")
        start = perf_counter()
        times = dict.fromkeys(("det", "tsr", "ocr", "recon", "init"), 0.0)
        pages: list[PipelineOutput] = []
        for indices in self._batches(list(range(len(images)))):
            chunk = [images[index] for index in indices]
            annotations = [samples[index] for index in indices]
            pages.extend(self._process_pages(chunk, annotations, td, tsr, ocr, times))
        times["total"] = max(0.0, _elapsed(start) - times["init"]) if pages else 0.0
        if len(pages) == 1:
            pages[0].timings_ms.update(times)
        return BatchPipelineOutput(pages, times)

    def _batches(self, items: list[_T]) -> Iterator[list[_T]]:
        for offset in range(0, len(items), self.cfg.batch_size):
            yield items[offset : offset + self.cfg.batch_size]

    def _process_pages(
        self,
        images: list[np.ndarray],
        samples: list[StructureSample | PageSample | None],
        td: str,
        tsr: str,
        ocr: str,
        times: dict[str, float],
    ) -> list[PipelineOutput]:
        if td == "pred" and self.detector is None:
            start = perf_counter()
            self._load_detector()
            times["init"] += _elapsed(start)

        start = perf_counter()
        if td == "gt":
            detections = [
                [
                    Box(
                        bbox=obj.bbox,
                        score=1.0,
                        class_id=int(obj.label == "table rotated"),
                        label=obj.label,
                        frame="page",
                    )
                    for obj in sample.objects
                    if obj.label in {"table", "table rotated"}
                ]
                for sample in samples
                if sample is not None
            ]
        else:
            detections = self._detect(images)
        det_ms = _elapsed(start)
        times["det"] += det_ms
        share = det_ms / len(images)
        pages = [
            PipelineOutput(
                [], [], {"det": share, "tsr": 0.0, "ocr": 0.0, "recon": 0.0}, [], []
            )
            for _ in images
        ]
        tables: list[_TableWork] = []
        for page, (image, sample, page_detections) in enumerate(
            zip(images, samples, detections, strict=True)
        ):
            page_truth = sample.tables if isinstance(sample, PageSample) else None
            if page_truth is not None and td == "gt":
                matches = {index: index for index in range(len(page_truth))}
            elif page_truth:
                matches = {
                    pred: gt
                    for gt, (pred, _) in match_boxes(
                        [item.bbox for item in page_detections],
                        [item.bbox for item in page_truth],
                    ).items()
                }
            else:
                matches = {}
            for index, detection in enumerate(page_detections):
                start = perf_counter()
                crop = (
                    Crop(image, [0.0, 0.0])
                    if td == "gt" and isinstance(sample, StructureSample)
                    else crop_table(image, detection.bbox, self.cfg.padding)
                )
                truth = (
                    page_truth[matches[index]]
                    if page_truth and index in matches
                    else None
                )
                tables.append(
                    _TableWork(
                        page, detection, crop, tsr_ms=_elapsed(start), truth=truth
                    )
                )
            if not page_detections:
                pages[page].warnings.append("NO_TABLE_DETECTED")

        if tables and tsr == "pred" and self.structure is None:
            start = perf_counter()
            self._load_structure()
            times["init"] += _elapsed(start)
        for batch in self._batches(tables):
            start = perf_counter()
            if tsr == "gt":
                predictions = [
                    (
                        StructureResult(0, 0, [], [], [])
                        if isinstance(samples[item.page], PageSample)
                        and samples[item.page].tables is not None
                        else _gt_structure(samples[item.page], item.crop)
                    )
                    for item in batch
                ]
            else:
                assert self.structure is not None
                predictions = self.structure.predict_batch(
                    [item.crop.image for item in batch]
                )
            shared_tsr = _elapsed(start) / len(batch)
            for table, prediction in zip(batch, predictions, strict=True):
                start = perf_counter()
                table.prediction = prediction
                table.cells = self._cells(prediction)
                if tsr == "pred" and self.cfg.tsr_grid is not None:
                    table.grid_changes = {}
                if tsr == "gt" and table.truth is not None:
                    if td == "pred":
                        table.cells, _ = project_gt_to_crop(
                            table.truth.cells, [], table.crop
                        )
                    else:
                        table.cells = [
                            replace(
                                cell,
                                bbox=to_crop(
                                    cell.bbox, table.crop.origin, table.crop.scale
                                ),
                            )
                            for cell in table.truth.cells
                        ]
                    table.prediction = StructureResult(
                        max(
                            (cell.row + cell.rowspan for cell in table.cells), default=0
                        ),
                        max(
                            (cell.col + cell.colspan for cell in table.cells), default=0
                        ),
                        [],
                        [1.0] if table.cells else [],
                    )
                table.tsr_ms += shared_tsr + _elapsed(start)

        self._ocr_tables(tables, samples, pages, ocr, td, times)
        for table in tables:
            start = perf_counter()
            page = pages[table.page]
            prediction = table.prediction
            assert prediction is not None
            page.html.append(cells_to_html(table.cells, include_text=True))
            md, md_warnings = cells_to_markdown(
                table.cells, prediction.n_rows, prediction.n_cols
            )
            page.markdown.append(md)
            page.warnings.extend(md_warnings)
            result = DiagnosticTableResult(
                table.detection.bbox,
                table.detection.score,
                table.crop.origin,
                prediction.n_rows,
                prediction.n_cols,
                [
                    replace(
                        cell,
                        bbox=to_page(cell.bbox, table.crop.origin, table.crop.scale),
                        frame="page",
                    )
                    for cell in table.cells
                ],
                {
                    "mean": (
                        sum(prediction.scores) / len(prediction.scores)
                        if prediction.scores
                        else 0.0
                    ),
                    "min": min(prediction.scores, default=0.0),
                },
                {"det": share, "tsr": table.tsr_ms, "ocr": table.ocr_ms},
                frame="page",
                crop_bbox=_crop_bounds(table.crop),
                ocr_lines=table.ocr_lines,
                grid_changes=table.grid_changes,
            )
            result.timings_ms["recon"] = _elapsed(start)
            page.tables.append(result)
            for key in ("tsr", "ocr", "recon"):
                duration = result.timings_ms[key]
                page.timings_ms[key] += duration
                times[key] += duration

        for page in pages:
            page.timings_ms["total"] = sum(page.timings_ms.values())
        return pages

    @staticmethod
    def _cells(prediction: StructureResult) -> list[Cell]:
        return [
            Cell(
                min(c["row_nums"]),
                min(c["column_nums"]),
                len(c["row_nums"]),
                len(c["column_nums"]),
                c["bbox"],
                is_header=c.get("column header", False),
                frame="crop",
            )
            for c in prediction.cells
        ]

    def _refine_grid(
        self, table: _TableWork, lines: list[TextLine], source: str
    ) -> None:
        if table.grid_changes is None:
            return
        assert table.prediction is not None and self.cfg.tsr_grid is not None
        objects, counts = wgr(
            table.prediction.objects, [line.bbox for line in lines], **self.cfg.tsr_grid
        )
        table.grid_changes = {"source": source, **counts}
        if any(counts.values()):
            table.prediction = postprocess(
                objects, CLASS_THRESHOLDS | (self.cfg.tsr_thresholds or {})
            )
            table.cells = self._cells(table.prediction)

    def _assign(
        self,
        cells: list[Cell],
        lines: list[TextLine],
        assignments: list[int | None] | None = None,
    ) -> list[str]:
        if self.cfg.ocr_clsa and self.cfg.ocr_clsa.get("split_enabled", True):
            cfg_fields = {
                k: v
                for k, v in self.cfg.ocr_clsa.items()
                if k in CLSAConfig.__dataclass_fields__
            }
            warnings, _ = clsa(cells, lines, CLSAConfig(**cfg_fields))
            if assignments is not None:
                assignments.extend([None] * len(lines))
            return warnings
        return assign_lines(cells, lines, assignments)

    def _ocr_tables(
        self,
        tables: list[_TableWork],
        samples: list[StructureSample | PageSample | None],
        pages: list[PipelineOutput],
        mode: str,
        td: str,
        times: dict[str, float],
    ) -> None:
        if mode == "gt":
            for table in tables:
                start = perf_counter()
                sample = samples[table.page]
                assert sample is not None
                words = [
                    TextLine(
                        to_crop(word.bbox, table.crop.origin), word.text, None, "crop"
                    )
                    for word in sample.words
                    if _center_in_crop(
                        to_crop(word.bbox, table.crop.origin), table.crop.image
                    )
                ]
                if table.truth is not None:
                    if td == "pred":
                        _, projected = project_gt_to_crop(
                            [], table.truth.words, table.crop
                        )
                        words = [
                            TextLine(word.bbox, word.text, None, "crop")
                            for word in projected
                        ]
                    else:
                        words = [
                            TextLine(
                                to_crop(word.bbox, table.crop.origin, table.crop.scale),
                                word.text,
                                None,
                                "crop",
                            )
                            for word in table.truth.words
                        ]
                elif isinstance(sample, PageSample) and sample.tables is not None:
                    words = []
                self._refine_grid(table, words, "gt_words_secondary")
                pages[table.page].warnings.extend(self._assign(table.cells, words))
                table.ocr_ms = _elapsed(start)
            return

        active = [table for table in tables if table.cells]
        if not active:
            return
        cell_rec = self.cfg.ocr_mode == "cell_rec"
        if cell_rec and any(table.grid_changes is not None for table in active):
            raise ValueError("Grid refinement requires crop-level word boxes")
        backend = self._get_ocr(cell_rec, times) if self.ocr_cache is None else None
        if not cell_rec:
            for batch in self._batches(active):
                start = perf_counter()
                images = [table.crop.image for table in batch]
                if self.ocr_cache is None:
                    assert backend is not None
                    lines = backend.predict_batch(images)
                else:
                    lines = self.ocr_cache.predict(
                        images,
                        lambda pending: self._get_ocr(False, times).predict_batch(
                            pending
                        ),
                    )
                share = _elapsed(start) / len(batch)
                for table, result in zip(batch, lines, strict=True):
                    start = perf_counter()
                    assignments: list[int | None] = []
                    self._refine_grid(table, result, "paddleocr_primary")
                    pages[table.page].warnings.extend(
                        self._assign(table.cells, result, assignments)
                    )
                    table.ocr_lines = [
                        {
                            **asdict(line),
                            "bbox": to_page(
                                line.bbox, table.crop.origin, table.crop.scale
                            ),
                            "cell_index": index,
                        }
                        for line, index in zip(result, assignments, strict=True)
                    ]
                    table.ocr_ms += share + _elapsed(start)
            return

        cells = []
        for table in active:
            start = perf_counter()
            for cell in table.cells:
                try:
                    crop = crop_table(table.crop.image, cell.bbox, padding=0)
                except ValueError as error:
                    pages[table.page].warnings.append(str(error))
                    continue
                cells.append((table, cell, crop.image))
            table.ocr_ms += _elapsed(start)
        for batch in self._batches(cells):
            start = perf_counter()
            assert backend is not None
            recognition = backend.recognize_batch([image for _, _, image in batch])
            share = _elapsed(start) / len(batch)
            for (table, cell, _), (cell.text, cell.ocr_conf) in zip(
                batch, recognition, strict=True
            ):
                table.ocr_ms += share


def _gt_structure(
    sample: StructureSample | PageSample | None, crop: Crop
) -> StructureResult:
    assert sample is not None
    objects = [
        {
            "label": "table" if obj.label == "table rotated" else obj.label,
            "bbox": to_crop(obj.bbox, crop.origin),
            "score": 1.0,
        }
        for obj in sample.objects
        if _center_in_crop(to_crop(obj.bbox, crop.origin), crop.image)
    ]
    return postprocess(objects, CLASS_THRESHOLDS)


def _crop_bounds(crop: Crop) -> list[float]:
    height, width = crop.image.shape[:2]
    return to_page([0.0, 0.0, float(width), float(height)], crop.origin, crop.scale)


def project_gt_to_crop(
    cells: list[Cell], words: list[Word], crop: Crop
) -> tuple[list[Cell], list[Word]]:
    bounds = _crop_bounds(crop)
    projected_cells: list[Cell] = []
    projected_words: list[Word] = []
    for cell in cells:
        clipped = intersect_bbox(cell.bbox, bounds)
        area = bbox_area(cell.bbox)
        if area > 0 and bbox_area(clipped) >= 0.5 * area:
            projected_cells.append(
                replace(cell, bbox=to_crop(clipped, crop.origin, crop.scale))
            )
    for word in words:
        clipped = intersect_bbox(word.bbox, bounds)
        if bbox_area(clipped) > 0:
            projected_words.append(
                replace(word, bbox=to_crop(clipped, crop.origin, crop.scale))
            )
    return projected_cells, projected_words


def _elapsed(start: float) -> float:
    return 1000 * (perf_counter() - start)


def _center_in_crop(bbox: list[float], image: np.ndarray) -> bool:
    x1, y1, x2, y2 = bbox
    return 0 <= (x1 + x2) / 2 < image.shape[1] and 0 <= (y1 + y2) / 2 < image.shape[0]
