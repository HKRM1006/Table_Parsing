"""Content measurements for matched, padded page crops in pixel xyxy."""

from collections.abc import Sequence
from math import ceil, floor
from statistics import median
from typing import Protocol

import numpy as np

from .cell_iou import _bbox_area, _intersect_bbox


class WordLike(Protocol):
    bbox: list[float]
    text: str


def _padded_crop_box(
    image_shape: tuple[int, ...], bbox: Sequence[float], padding: int
) -> list[float]:
    height, width = image_shape[:2]
    x1, y1, x2, y2 = bbox
    left = max(0, floor(x1) - padding)
    top = max(0, floor(y1) - padding)
    right = min(width, ceil(x2) + padding)
    bottom = min(height, ceil(y2) + padding)
    if left >= right or top >= bottom:
        raise ValueError(f"Empty crop for bbox {list(bbox)}")
    return [float(left), float(top), float(right), float(bottom)]


def median_text_height(words: Sequence[WordLike]) -> float:
    return float(median(word.bbox[3] - word.bbox[1] for word in words))


def page_content(
    image: np.ndarray,
    truth: list[dict],
    matched: dict[int, list[float]],
    words: Sequence[WordLike],
    padding: int,
    tau: float,
) -> list[dict]:
    rows = []
    for index, annotation in enumerate(truth):
        if index not in matched:
            rows.append(
                {
                    "status": "missed",
                    "complete": False,
                    "clean": False,
                    "td_pass": False,
                }
            )
            continue
        box = _padded_crop_box(image.shape, matched[index], padding)
        rows.append(content_metrics(box, annotation["bbox"], words, tau))
    return rows


def content_metrics(
    crop: list[float], truth: list[float], words: Sequence[WordLike], tau: float
) -> dict:
    if tau < 0 or _bbox_area(truth) <= 0 or _bbox_area(crop) <= 0:
        raise ValueError("Invalid tolerance or page boxes")
    inside = []
    foreign = 0
    for word in words:
        x1, y1, x2, y2 = word.bbox
        if not word.text.strip() or x1 >= x2 or y1 >= y2:
            continue
        if (
            truth[0] <= (x1 + x2) / 2 < truth[2]
            and truth[1] <= (y1 + y2) / 2 < truth[3]
        ):
            inside.append(word)
        elif _bbox_area(_intersect_bbox(crop, word.bbox)) > 0:
            foreign += 1
    result = {
        "frame": "page",
        "bbox": crop,
        "foreign_components": foreign,
        "clean": foreign == 0,
        "excess": (_bbox_area(crop) - _bbox_area(_intersect_bbox(crop, truth)))
        / _bbox_area(truth),
        "td_pass": False,
        "complete": False,
        "status": "no_content",
    }
    if inside:
        signed = [
            min(w.bbox[0] for w in inside) - crop[0],
            min(w.bbox[1] for w in inside) - crop[1],
            crop[2] - max(w.bbox[2] for w in inside),
            crop[3] - max(w.bbox[3] for w in inside),
        ]
        height = median_text_height(inside)
        complete = min(signed) >= -tau
        result.update(
            status="ok",
            signed_px=signed,
            signed_height=[v / height for v in signed],
            complete=complete,
            td_pass=complete and foreign == 0,
        )
    return result
