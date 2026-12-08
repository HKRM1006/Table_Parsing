"""Remove ruled lines with constraints from PubTables-1M annotations."""

from collections.abc import Sequence
from math import ceil, floor
from typing import Literal

import cv2
import numpy as np

from src.preprocessing.pubtables import ObjectAnnotation, Word

LineMode = Literal["all", "vertical_only", "horizontal_only", "keep_header_rule"]
Inpaint = Literal["telea", "navier_stokes", "median"]


def remove_lines(
    image: np.ndarray,
    objects: Sequence[ObjectAnnotation],
    words: Sequence[Word],
    mode: LineMode,
    *,
    kernel_divisor: int = 40,
    min_kernel: int = 15,
    inpaint: Inpaint = "telea",
) -> tuple[np.ndarray, dict]:
    if mode not in {"all", "vertical_only", "horizontal_only", "keep_header_rule"}:
        raise ValueError(f"Unsupported line removal mode: {mode}")
    if min(kernel_divisor, min_kernel) < 1 or inpaint not in {
        "telea",
        "navier_stokes",
        "median",
    }:
        raise ValueError("Invalid line removal kernel or inpaint method")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 7
    )
    height, width = ink.shape
    horizontal_band = np.zeros_like(ink)
    vertical_band = np.zeros_like(ink)
    preserved: list[float] = []
    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        if obj.label == "table row":
            for edge in (y1, y2):
                _mark(horizontal_band, x1, edge - 3, x2, edge + 4)
        if obj.label == "table column":
            for edge in (x1, x2):
                _mark(vertical_band, edge - 3, y1, edge + 4, y2)
        if obj.label == "table":
            preserved.extend((y1, y2))
        if obj.label == "table column header":
            preserved.append(y2)
    if mode == "keep_header_rule":
        for edge in preserved:
            _mark(horizontal_band, 0, edge - 3, width, edge + 4, value=0)
    horizontal = max(min_kernel, width // kernel_divisor)
    vertical = max(min_kernel, height // kernel_divisor)
    mask = np.zeros_like(ink)
    if mode != "vertical_only":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal, 1))
        mask |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel) & horizontal_band
    if mode != "horizontal_only":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical))
        mask |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel) & vertical_band
    for word in words:
        x1, y1, x2, y2 = word.bbox
        _mark(mask, x1 + 1, y1 + 1, x2 - 1, y2 - 1, value=0)
    if mode == "keep_header_rule":
        for edge in preserved:
            _mark(mask, 0, edge - 3, width, edge + 4, value=0)

    pixels = int(np.count_nonzero(mask))
    meta = {
        "mode": mode,
        "kernel_horizontal": horizontal,
        "kernel_vertical": vertical,
        "inpaint": inpaint,
        "pixels": pixels,
    }
    if not pixels:
        return image.copy(), meta
    if inpaint == "median":
        output = image.copy()
        affected = mask != 0
        output[affected] = cv2.medianBlur(image, 7)[affected]
    else:
        method = cv2.INPAINT_TELEA if inpaint == "telea" else cv2.INPAINT_NS
        output = cv2.inpaint(image, mask, 3, method)
    return output, meta


def _mark(
    mask: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    value: int = 255,
) -> None:
    height, width = mask.shape
    left, top = max(0, floor(x1)), max(0, floor(y1))
    right, bottom = min(width, ceil(x2)), min(height, ceil(y2))
    if left < right and top < bottom:
        mask[top:bottom, left:right] = value
