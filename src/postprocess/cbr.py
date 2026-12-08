"""T1 (CBR): Content-aware Boundary Refinement in page pixel coordinates."""

from dataclasses import replace

import cv2
import numpy as np

from src.config.types import Box


def cbr(
    image: np.ndarray,
    detection: Box,
    *,
    max_expand: int,
    max_shrink: int,
    margin: int,
    dilate_h_ratio: float,
    gap_ratio: float,
    mode: str,
    min_area: int = 3,
) -> Box:
    if mode not in {"snap_in", "snap_out", "snap_both"}:
        raise ValueError(mode)
    box = np.asarray(detection.bbox, dtype=float)
    height, width = image.shape[:2]
    left, top = np.maximum(0, np.floor(box[:2]).astype(int) - max_expand)
    right, bottom = np.minimum(
        [width, height], np.ceil(box[2:]).astype(int) + max_expand
    )
    window = image[top:bottom, left:right]
    if not window.size:
        return detection
    gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY) if window.ndim == 3 else window
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink)
    centers = centers[1:] + [left, top]
    inside = ((centers >= box[:2]) & (centers < box[2:])).all(axis=1)
    valid = stats[1:, 4] >= min_area
    if not (inside & valid).any():
        return detection
    text_height = float(np.median(stats[1:, 3][inside & valid]))
    radius = round(dilate_h_ratio * text_height / 2)
    joined = cv2.dilate(ink, np.ones((1, 2 * radius + 1), dtype=np.uint8))
    _, labels, _, _ = cv2.connectedComponentsWithStats(joined)
    y, x = np.nonzero(ink)
    groups = labels[y, x]
    order = np.argsort(groups)
    accepted = []
    for indices in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        if len(indices) < min_area:
            continue
        xs, ys = x[indices] + left, y[indices] + top
        low = np.array([xs.min(), ys.min()])
        high = np.array([xs.max() + 1, ys.max() + 1])
        overlap = np.minimum(high, box[2:]) - np.maximum(low, box[:2])
        if max(overlap) > 0 and min(overlap) >= -gap_ratio * text_height:
            accepted.append([*low, *high])
    if not accepted:
        return detection
    bounds = np.array(accepted)
    proposed = np.r_[
        bounds[:, :2].min(axis=0) - margin, bounds[:, 2:].max(axis=0) + margin
    ]
    direction = np.array([-1, -1, 1, 1])
    shift = np.clip(
        (proposed - box) * direction,
        0 if mode == "snap_out" else -max_shrink,
        0 if mode == "snap_in" else max_expand,
    )
    result = np.clip(box + shift * direction, 0, [width, height, width, height])
    return (
        replace(detection, bbox=result.tolist())
        if (result[2:] > result[:2]).all()
        else detection
    )


refine = cbr
