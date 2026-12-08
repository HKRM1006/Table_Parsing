"""R2-O1 (CLSA): Multi-Column OCR Line Splitting & Boundary-Aware Cell Assignment."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.config.types import Cell, TextLine

from .assign import _overlap


@dataclass(frozen=True)
class CLSAConfig:
    split_enabled: bool = True
    split_ioa_thr: float = 0.80
    min_col_overlap_px: float = 4.0
    min_col_overlap_frac: float = 0.08
    min_line_width_ratio: float = 1.2
    assign_ioa_thr: float = 0.50
    center_fallback: bool = True
    split_mode: str = (
        "proportional_word"  # "proportional_word" | "proportional_char_snap"
    )


def _median_cell_width(cells: list[Cell]) -> float:
    widths = sorted(
        max(0.0, c.bbox[2] - c.bbox[0]) for c in cells if c.bbox[2] > c.bbox[0]
    )
    if not widths:
        return 0.0
    return widths[len(widths) // 2]


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _finalize_cells(cells: list[Cell], groups: list[list[TextLine]]) -> None:
    """Identical reading-order sorting and text joining as `src.postprocess.assign`."""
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


def clsa(
    cells: list[Cell],
    lines: Sequence[TextLine],
    cfg: CLSAConfig,
) -> tuple[list[str], dict[str, Any]]:
    """Assign OCR lines to cells with optional multi-column proportional splitting."""
    warnings: list[str] = []
    groups: list[list[TextLine]] = [[] for _ in cells]
    med_cw = _median_cell_width(cells)

    n_wide = 0
    n_split = 0
    n_tokens_redistributed = 0

    for line in lines:
        x1, y1, x2, y2 = line.bbox
        lw = max(0.0, x2 - x1)
        lh = max(0.0, y2 - y1)
        cy = (y1 + y2) / 2.0
        is_wide = med_cw > 0 and lw > 1.5 * med_cw
        if is_wide:
            n_wide += 1

        matches = [_overlap(line, cell) for cell in cells]
        best = max(range(len(cells)), key=matches.__getitem__, default=None)
        best_ioa = matches[best] if best is not None else 0.0

        did_split = False
        if (
            cfg.split_enabled
            and cells
            and lw > 0
            and lh > 0
            and best_ioa < cfg.split_ioa_thr
            and (med_cw <= 0 or lw >= cfg.min_line_width_ratio * med_cw)
        ):
            min_h_ov = max(cfg.min_col_overlap_px, cfg.min_col_overlap_frac * lw)
            hit_indices: list[int] = []
            for idx, cell in enumerate(cells):
                cx1, cy1, cx2, cy2 = cell.bbox
                v_ov = min(y2, cy2) - max(y1, cy1)
                if not ((cy1 <= cy <= cy2) or (lh > 0 and v_ov / lh >= 0.35)):
                    continue
                h_ov = min(x2, cx2) - max(x1, cx1)
                if h_ov >= min_h_ov:
                    hit_indices.append(idx)

            hit_indices.sort(key=lambda i: (cells[i].bbox[0], cells[i].bbox[2]))
            tokens = _tokenize_with_spans(line.text.strip())
            if len(hit_indices) >= 2 and len(tokens) >= 2:
                text_clean = line.text.strip()
                total_len = max(1, len(text_clean))
                cell_tokens: dict[int, list[tuple[str, float, float]]] = {}
                for tok, s_i, e_i in tokens:
                    tx1 = x1 + (s_i / total_len) * lw
                    tx2 = x1 + (e_i / total_len) * lw
                    tcx = 0.5 * (tx1 + tx2)
                    target: int | None = None
                    if cfg.split_mode == "proportional_char_snap":
                        best_ov = -1.0
                        for idx in hit_indices:
                            cx1, _, cx2, _ = cells[idx].bbox
                            ov = min(tx2, cx2) - max(tx1, cx1)
                            if ov > best_ov:
                                best_ov = ov
                                target = idx
                        if best_ov <= 0:
                            target = min(
                                hit_indices,
                                key=lambda i: abs(
                                    tcx - 0.5 * (cells[i].bbox[0] + cells[i].bbox[2])
                                ),
                            )
                    else:
                        for idx in hit_indices:
                            cx1, _, cx2, _ = cells[idx].bbox
                            if cx1 <= tcx <= cx2:
                                target = idx
                                break
                        if target is None:
                            target = min(
                                hit_indices,
                                key=lambda i: abs(
                                    tcx - 0.5 * (cells[i].bbox[0] + cells[i].bbox[2])
                                ),
                            )
                    assert target is not None
                    cell_tokens.setdefault(target, []).append((tok, tx1, tx2))

                if len(cell_tokens) >= 2:
                    for idx, parts in cell_tokens.items():
                        sub_text = " ".join(p[0] for p in parts)
                        sub_x1 = min(p[1] for p in parts)
                        sub_x2 = max(p[2] for p in parts)
                        groups[idx].append(
                            TextLine(
                                bbox=[sub_x1, y1, sub_x2, y2],
                                text=sub_text,
                                conf=line.conf,
                                frame="crop",
                            )
                        )
                    did_split = True
                    n_split += 1
                    n_tokens_redistributed += len(tokens)

        if did_split:
            continue

        if best is None or best_ioa < cfg.assign_ioa_thr:
            if cfg.center_fallback:
                cx = (x1 + x2) / 2.0
                best = next(
                    (
                        idx
                        for idx, cell in enumerate(cells)
                        if cell.bbox[0] <= cx <= cell.bbox[2]
                        and cell.bbox[1] <= cy <= cell.bbox[3]
                    ),
                    None,
                )
            else:
                best = None

        if best is None:
            warnings.append(f"Unassigned OCR line: {line.text}")
        else:
            groups[best].append(line)

    _finalize_cells(cells, groups)
    return warnings, {
        "n_wide_lines": n_wide,
        "n_lines_split": n_split,
        "n_tokens_redistributed": n_tokens_redistributed,
    }


assign_lines_clsa = clsa
