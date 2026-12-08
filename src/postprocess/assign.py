"""Assign OCR text lines to table cells (crop pixel coordinates)."""

from collections.abc import Sequence

from src.config.types import Cell, TextLine


def _overlap(line: TextLine, cell: Cell) -> float:
    x1, y1, x2, y2 = line.bbox
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 0.0
    ax, ay, bx, by = cell.bbox
    width = max(0.0, min(x2, bx) - max(x1, ax))
    height = max(0.0, min(y2, by) - max(y1, ay))
    return width * height / area


def assign_lines(
    cells: list[Cell],
    lines: Sequence[TextLine],
    assignments: list[int | None] | None = None,
) -> list[str]:
    warnings: list[str] = []
    groups: list[list[TextLine]] = [[] for _ in cells]
    for line in lines:
        matches = [_overlap(line, cell) for cell in cells]
        best = max(range(len(cells)), key=matches.__getitem__, default=None)
        if best is None or matches[best] < 0.5:
            x1, y1, x2, y2 = line.bbox
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            best = next(
                (
                    index
                    for index, cell in enumerate(cells)
                    if cell.bbox[0] <= x <= cell.bbox[2]
                    and cell.bbox[1] <= y <= cell.bbox[3]
                ),
                None,
            )
        if assignments is not None:
            assignments.append(best)
        if best is None:
            warnings.append(f"Unassigned OCR line: {line.text}")
        else:
            groups[best].append(line)

    for cell, group in zip(cells, groups, strict=True):
        rows: list[list[TextLine]] = []
        for line in sorted(group, key=lambda item: (item.bbox[1], item.bbox[0])):
            if rows:
                anchor = rows[-1][0].bbox
                height = min(anchor[3] - anchor[1], line.bbox[3] - line.bbox[1])
                overlap = min(anchor[3], line.bbox[3]) - max(anchor[1], line.bbox[1])
                if height > 0 and overlap >= height / 2:
                    rows[-1].append(line)
                    continue
            rows.append([line])
        ordered = [
            line for row in rows for line in sorted(row, key=lambda item: item.bbox[0])
        ]
        cell.text = " ".join(line.text.strip() for line in ordered if line.text.strip())
        weighted = [
            (line.conf, len(line.text.strip()))
            for line in ordered
            if line.conf is not None and line.text.strip()
        ]
        cell.ocr_conf = (
            sum(conf * size for conf, size in weighted)
            / sum(size for _, size in weighted)
            if weighted
            else None
        )
    return warnings
