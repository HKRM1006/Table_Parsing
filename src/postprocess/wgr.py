"""S1 (WGR): Whitespace-guided Grid Refinement in crop pixel coordinates."""

from copy import deepcopy
from statistics import median


def gaps(
    intervals: list[tuple[float, float]], minimum: float
) -> list[tuple[float, float]]:
    result = []
    end = None
    for lo, hi in sorted(intervals):
        if end is not None and lo - end >= minimum:
            result.append((end, lo))
        end = hi if end is None else max(end, hi)
    return result


def wgr(
    objects: list[dict],
    boxes: list[list[float]],
    *,
    variant: str,
    min_gap: float,
    snap_tol: float,
    straddle_frac: float,
    split_h_ratio: float,
    on_conflict: str,
) -> tuple[list[dict], dict[str, int]]:
    if variant not in {"rows", "cols", "both"} or on_conflict not in {"keep", "merge"}:
        raise ValueError("Invalid grid policy")
    counts = {"snapped": 0, "merged": 0, "split": 0}
    output = deepcopy(objects)
    tables = [obj for obj in output if obj["label"] == "table"]
    if not tables:
        return output, counts
    bounds = max(tables, key=lambda obj: obj["score"])["bbox"]
    words = [
        b
        for b in boxes
        if all(
            b[d] < b[d + 2] and bounds[d] <= (b[d] + b[d + 2]) / 2 <= bounds[d + 2]
            for d in (0, 1)
        )
    ]
    if not words:
        return output, counts
    for axis, label, mode in [(0, "table column", "cols"), (1, "table row", "rows")]:
        if variant not in {mode, "both"}:
            continue
        bands = sorted(
            (obj for obj in output if obj["label"] == label),
            key=lambda obj: obj["bbox"][axis],
        )
        if not bands:
            continue
        intervals = [(b[axis], b[axis + 2]) for b in words]
        spaces = gaps(intervals, min_gap)
        typical = median(obj["bbox"][axis + 2] - obj["bbox"][axis] for obj in bands)
        adjusted = [bands[0]]
        for band in bands[1:]:
            previous = adjusted[-1]["bbox"]
            current = band["bbox"]
            boundary = (previous[axis + 2] + current[axis]) / 2
            centers = [
                (lo + hi) / 2
                for lo, hi in spaces
                if previous[axis] < (lo + hi) / 2 < current[axis + 2]
            ]
            target = min(centers, key=lambda v: abs(v - boundary), default=None)
            if target is not None and abs(target - boundary) <= snap_tol:
                counts["snapped"] += int(
                    previous[axis + 2] != target or current[axis] != target
                )
                previous[axis + 2] = current[axis] = target
            elif on_conflict == "merge":
                nearby = [
                    (lo, hi)
                    for lo, hi in intervals
                    if lo < current[axis + 2] and hi > previous[axis]
                ]
                crossing = sum(lo < boundary < hi for lo, hi in nearby)
                if crossing and crossing / len(nearby) >= straddle_frac:
                    previous[axis + 2] = max(previous[axis + 2], current[axis + 2])
                    counts["merged"] += 1
                    continue
            adjusted.append(band)
        output = [obj for obj in output if obj["label"] != label]
        for band in adjusted:
            box = band["bbox"]
            if axis == 1 and box[3] - box[1] > split_h_ratio * typical:
                cuts = [(lo + hi) / 2 for lo, hi in spaces if box[1] < lo < hi < box[3]]
                for cut in cuts:
                    upper = deepcopy(band)
                    upper["bbox"][3] = cut
                    output.append(upper)
                    box[1] = cut
                    counts["split"] += 1
            output.append(band)
    return output, counts


refine_grid = wgr
