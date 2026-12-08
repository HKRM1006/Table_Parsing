"""Table cropping with pipeline padding and page/crop coordinate transforms (`xyxy` pixel)."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np


@dataclass(frozen=True)
class Crop:
    image: np.ndarray
    origin: list[float]
    scale: float = 1.0
    frame: str = "crop"


def to_page(bbox: list[float], origin: list[float], scale: float = 1.0) -> list[float]:
    return [value / scale + origin[index % 2] for index, value in enumerate(bbox)]


def to_crop(bbox: list[float], origin: list[float], scale: float = 1.0) -> list[float]:
    return [(value - origin[index % 2]) * scale for index, value in enumerate(bbox)]


def crop_table(image: np.ndarray, bbox: list[float], padding: int = 3) -> Crop:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    left, top = max(0, floor(x1) - padding), max(0, floor(y1) - padding)
    right, bottom = min(width, ceil(x2) + padding), min(height, ceil(y2) + padding)
    if x2 <= x1 or y2 <= y1 or left >= right or top >= bottom:
        raise ValueError(f"Invalid crop bbox: {bbox}")
    return Crop(image[top:bottom, left:right], [float(left), float(top)])


def bbox_area(bbox: list[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersect_bbox(box: list[float], bounds: list[float]) -> list[float]:
    return [
        max(box[0], bounds[0]),
        max(box[1], bounds[1]),
        min(box[2], bounds[2]),
        min(box[3], bounds[3]),
    ]
