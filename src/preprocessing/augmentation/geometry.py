"""Rotate RGB table crops together with their annotations."""

from collections.abc import Sequence
from dataclasses import replace
from math import ceil, isfinite

import cv2
import numpy as np

from src.preprocessing.pubtables import ObjectAnnotation, Word


def rotate(
    image: np.ndarray,
    objects: Sequence[ObjectAnnotation],
    words: Sequence[Word],
    theta_deg: float,
    *,
    expand: bool = True,
) -> tuple[np.ndarray, list[ObjectAnnotation], list[Word], dict]:
    if not isfinite(theta_deg):
        raise ValueError("Rotation angle must be finite")
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), theta_deg, 1.0)
    out_width, out_height = width, height
    if expand:
        cosine, sine = np.abs(matrix[0, :2])
        out_width = ceil(width * cosine + height * sine)
        out_height = ceil(height * cosine + width * sine)
        matrix[:, 2] += [(out_width - width) / 2, (out_height - height) / 2]
    output = cv2.warpAffine(
        image, matrix, (out_width, out_height), borderValue=(255, 255, 255)
    )
    meta = {
        "angle_deg": theta_deg,
        "matrix": matrix.tolist(),
        "frame": "crop",
        "objects": [],
        "words": [],
    }

    size = (out_width, out_height)
    new_objects, new_words = [], []
    for index, obj in enumerate(objects):
        box, polygon = project_box(obj.bbox, matrix, size)
        if _area(box) >= 4:
            new_objects.append(replace(obj, bbox=box))
            meta["objects"].append({"index": index, "polygon": polygon})
    for index, word in enumerate(words):
        box, polygon = project_box(word.bbox, matrix, size)
        if _area(box) >= 4:
            new_words.append(replace(word, bbox=box))
            meta["words"].append({"index": index, "polygon": polygon})
    return output, new_objects, new_words, meta


def project_box(
    box: list[float], matrix: np.ndarray, size: tuple[int, int]
) -> tuple[list[float], list[list[float]]]:
    left, top, right, bottom = box
    corners = np.array(
        [[left, top, 1], [right, top, 1], [right, bottom, 1], [left, bottom, 1]]
    )
    polygon = corners @ matrix.T
    low = np.clip(polygon.min(axis=0), 0, size)
    high = np.clip(polygon.max(axis=0), 0, size)
    return [*low.tolist(), *high.tolist()], polygon.tolist()


def _area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])
