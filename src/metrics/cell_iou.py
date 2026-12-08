"""Box IoU, matching, and cell-level IoU / F1@0.5 metrics."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _bbox_area(bbox: list[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _intersect_bbox(left: list[float], right: list[float]) -> list[float]:
    return [
        max(left[0], right[0]),
        max(left[1], right[1]),
        min(left[2], right[2]),
        min(left[3], right[3]),
    ]


def bbox_iou(left: list[float], right: list[float]) -> float:
    intersection = _bbox_area(_intersect_bbox(left, right))
    union = _bbox_area(left) + _bbox_area(right) - intersection
    return intersection / union if union else 0.0


def match_boxes(
    predicted: list[list[float]],
    ground_truth: list[list[float]],
    threshold: float = 0.5,
) -> dict[int, tuple[int, float]]:
    """Match each GT box with a distinct prediction, strongest overlap first."""
    candidates = sorted(
        (
            (bbox_iou(pred, gt), gt_index, pred_index)
            for gt_index, gt in enumerate(ground_truth)
            for pred_index, pred in enumerate(predicted)
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    matches: dict[int, tuple[int, float]] = {}
    used: set[int] = set()
    for overlap, gt_index, pred_index in candidates:
        if overlap < threshold:
            break
        if gt_index not in matches and pred_index not in used:
            matches[gt_index] = (pred_index, overlap)
            used.add(pred_index)
    return matches


def match_cells(
    predicted: list[list[float]], ground_truth: list[list[float]]
) -> dict[int, int]:
    if not predicted or not ground_truth:
        return {}
    matrix = np.array(
        [[bbox_iou(gt, pred) for pred in predicted] for gt in ground_truth]
    )
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return {int(row): int(col) for row, col in zip(rows, cols) if matrix[row, col] > 0}


def cell_iou(
    pred_cells: list[list[float]], gt_cells: list[list[float]]
) -> dict[str, float]:
    matched = np.array([], dtype=float)
    if pred_cells and gt_cells:
        matrix = np.array(
            [[bbox_iou(pred, gt) for gt in gt_cells] for pred in pred_cells]
        )
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        matched = matrix[rows, cols]
    tp = int(np.count_nonzero(matched >= 0.5))
    precision = tp / len(pred_cells) if pred_cells else 0.0
    recall = tp / len(gt_cells) if gt_cells else 0.0
    return {
        "cell_iou": float(matched.sum()) / max(len(pred_cells), len(gt_cells), 1),
        "cell_iou_matched": float(matched.mean()) if matched.size else 0.0,
        "cell_precision@0.5": precision,
        "cell_recall@0.5": recall,
        "cell_f1@0.5": (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
    }
