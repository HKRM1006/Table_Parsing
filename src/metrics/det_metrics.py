"""COCO mAP metrics for table detection."""

from contextlib import redirect_stdout
from io import StringIO
from typing import TypedDict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .cell_iou import bbox_iou


class DetectionRecord(TypedDict):
    boxes: list[list[float]]
    labels: list[int]
    scores: list[float]


class GroundTruthRecord(TypedDict):
    boxes: list[list[float]]
    labels: list[int]


def _xywh(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def map50(
    preds: list[DetectionRecord],
    gts: list[GroundTruthRecord],
    conf: float = 0.5,
    *,
    full_iou_range: bool = False,
) -> dict[str, float]:
    annotations: list[dict] = []
    predictions: list[dict] = []
    categories: set[int] = set()
    tp = fp = 0
    for image_id, (pred, gt) in enumerate(zip(preds, gts, strict=True), start=1):
        categories.update(gt["labels"])
        categories.update(pred["labels"])
        for box, label in zip(gt["boxes"], gt["labels"], strict=True):
            xywh = _xywh(box)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": xywh,
                    "area": xywh[2] * xywh[3],
                    "iscrowd": 0,
                }
            )
        ordered = sorted(
            zip(pred["boxes"], pred["labels"], pred["scores"], strict=True),
            key=lambda item: item[2],
            reverse=True,
        )
        remaining = set(range(len(gt["boxes"])))
        for box, label, score in ordered:
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": _xywh(box),
                    "score": score,
                }
            )
            if score < conf:
                continue
            overlap, index = max(
                (
                    (bbox_iou(box, gt["boxes"][idx]), idx)
                    for idx in remaining
                    if gt["labels"][idx] == label
                ),
                default=(0.0, -1),
            )
            if overlap >= 0.5:
                tp += 1
                remaining.remove(index)
            else:
                fp += 1

    ap = ap_all = 0.0
    if annotations and predictions:
        with redirect_stdout(StringIO()):
            coco = COCO()
            coco.dataset = {
                "info": {},
                "images": [{"id": index} for index in range(1, len(gts) + 1)],
                "annotations": annotations,
                "categories": [
                    {"id": label, "name": str(label)} for label in sorted(categories)
                ],
            }
            coco.createIndex()
            evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
            if not full_iou_range:
                evaluator.params.iouThrs = np.array([0.5])
            evaluator.evaluate()
            evaluator.accumulate()
            precisions = evaluator.eval["precision"][:, :, :, 0, -1]
        valid_at_50 = precisions[0][precisions[0] >= 0]
        valid_across_thresholds = precisions[precisions >= 0]
        ap = float(valid_at_50.mean()) if valid_at_50.size else 0.0
        if valid_across_thresholds.size:
            ap_all = float(valid_across_thresholds.mean())
    metrics = {
        "map50": ap,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / len(annotations) if annotations else 0.0,
    }
    if full_iou_range:
        metrics["map50_95"] = ap_all
    return metrics


def map_at_thresholds(
    preds: list[DetectionRecord],
    gts: list[GroundTruthRecord],
    thresholds: tuple[float, ...] = (0.5, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> dict[str, float]:
    """Compute COCO mAP at each specified IoU threshold plus the mean."""
    annotations: list[dict] = []
    predictions: list[dict] = []
    categories: set[int] = set()
    for image_id, (pred, gt) in enumerate(zip(preds, gts, strict=True), start=1):
        categories.update(gt["labels"])
        categories.update(pred["labels"])
        for box, label in zip(gt["boxes"], gt["labels"], strict=True):
            xywh = _xywh(box)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": xywh,
                    "area": xywh[2] * xywh[3],
                    "iscrowd": 0,
                }
            )
        for box, label, score in zip(
            pred["boxes"], pred["labels"], pred["scores"], strict=True
        ):
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": _xywh(box),
                    "score": score,
                }
            )

    result = {f"map{round(thr * 100)}": 0.0 for thr in thresholds}
    result["map_mean"] = 0.0
    if not (annotations and predictions):
        return result

    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = {
            "info": {},
            "images": [{"id": index} for index in range(1, len(gts) + 1)],
            "annotations": annotations,
            "categories": [
                {"id": label, "name": str(label)} for label in sorted(categories)
            ],
        }
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
        evaluator.params.iouThrs = np.array(thresholds, dtype=float)
        evaluator.evaluate()
        evaluator.accumulate()
        precisions = evaluator.eval["precision"][:, :, :, 0, -1]

    for idx, thr in enumerate(thresholds):
        valid = precisions[idx][precisions[idx] >= 0]
        result[f"map{round(thr * 100)}"] = float(valid.mean()) if valid.size else 0.0
    valid_all = precisions[precisions >= 0]
    result["map_mean"] = float(valid_all.mean()) if valid_all.size else 0.0
    return result
