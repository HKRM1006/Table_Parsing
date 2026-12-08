"""T4 (OEF): Multi-scale TTA box fusion (`none`, `wbf`, `median`, `outer_edge`)."""

import numpy as np

from src.config.types import Box
from src.preprocessing.crop import bbox_area, intersect_bbox

try:
    from ensemble_boxes import weighted_boxes_fusion
except ImportError:
    weighted_boxes_fusion = None

_LABEL_NAMES = {0: "table", 1: "table rotated"}


def oef(
    scales: list[list[Box]],
    size: tuple[int, int],
    method: str,
    iou_thr: float,
    s_min: float,
) -> list[Box]:
    if method not in {"none", "wbf", "median", "outer_edge"}:
        raise ValueError(method)
    filtered = [
        [d for d in scale if d.score >= s_min and bbox_area(d.bbox) > 0]
        for scale in scales
    ]
    pending = sorted((d for scale in filtered for d in scale), key=lambda d: -d.score)
    if method == "none" or not pending:
        return pending
    if method == "wbf":
        if weighted_boxes_fusion is None:
            raise ImportError("Install `ensemble-boxes` to use method='wbf'")
        limits = np.array([*size, *size])
        boxes, scores, labels = weighted_boxes_fusion(
            [
                [(np.array(d.bbox) / limits).tolist() for d in scale]
                for scale in filtered
            ],
            [[d.score for d in scale] for scale in filtered],
            [[d.class_id for d in scale] for scale in filtered],
            iou_thr=iou_thr,
        )
        return [
            Box(
                bbox=(box * limits).tolist(),
                score=float(score),
                class_id=int(label),
                label=_LABEL_NAMES.get(int(label), "table"),
                frame="page",
            )
            for box, score, label in zip(boxes, scores, labels, strict=True)
        ]
    output = []
    while pending:
        anchor = pending[0]
        group = [anchor.bbox]
        remaining = []
        for d in pending[1:]:
            overlap = bbox_area(intersect_bbox(d.bbox, anchor.bbox))
            union = bbox_area(d.bbox) + bbox_area(anchor.bbox) - overlap
            if d.class_id == anchor.class_id and overlap / union >= iou_thr:
                group.append(d.bbox)
            else:
                remaining.append(d)
        coords = np.array(group)
        box = (
            np.median(coords, axis=0)
            if method == "median"
            else np.r_[coords[:, :2].min(axis=0), coords[:, 2:].max(axis=0)]
        )
        output.append(
            Box(
                bbox=box.tolist(),
                score=anchor.score,
                class_id=anchor.class_id,
                label=anchor.label,
                frame=anchor.frame,
            )
        )
        pending = remaining
    return output


fuse = oef
