"""R2-T1a (WBT): Whitespace-Gap Border Trimming for TD purity improvement at 1x YOLO cost."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src.config.types import Box


@dataclass(frozen=True)
class WBTConfig:
    max_trim_px: int = 24
    gap_min_px: int = 6
    ink_row_frac_thr: float = 0.01
    outer_band_max_px: int = 20
    trim_sides: str = "tb"  # "tb" (top/bottom) | "tblr" (all 4 sides)
    ink_gray_thr: int = 225


def _find_outer_trim(
    profile: np.ndarray,
    *,
    max_trim: int,
    gap_min: int,
    ink_thr: float,
    outer_band_max: int,
) -> int:
    """Detect a stray outer ink band separated by a clear whitespace gutter from the table body."""
    length = len(profile)
    limit = min(max_trim, length // 4)
    if limit <= gap_min + 2:
        return 0
    is_ink = profile[: limit + gap_min + 2] >= ink_thr
    first_ink = 0
    while first_ink < limit and not is_ink[first_ink]:
        first_ink += 1
    if first_ink >= limit:
        return limit

    pos = first_ink
    while pos < limit:
        if not is_ink[pos]:
            gap_start = pos
            while pos < len(is_ink) and not is_ink[pos]:
                pos += 1
            gap_len = pos - gap_start
            band_thickness = gap_start - first_ink
            if gap_len >= gap_min and 1 <= band_thickness <= outer_band_max:
                return min(limit, max(0, pos - 1))
        else:
            pos += 1
    return max(0, first_ink - 1) if first_ink >= 2 else 0


def trim_box_wbt(
    image: np.ndarray,
    box: list[float],
    cfg: WBTConfig,
) -> tuple[list[float], dict[str, int]]:
    """Trim stray text bands / whitespace margins inward from a YOLO table box."""
    h_img, w_img = image.shape[:2]
    x1 = max(0, min(w_img - 1, round(box[0])))
    y1 = max(0, min(h_img - 1, round(box[1])))
    x2 = max(x1 + 1, min(w_img, round(box[2])))
    y2 = max(y1 + 1, min(h_img, round(box[3])))

    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return list(box), {"top": 0, "bottom": 0, "left": 0, "right": 0}

    gray = crop.mean(axis=2) if crop.ndim == 3 else crop.astype(np.float32)
    ink = (gray < cfg.ink_gray_thr).astype(np.float32)

    row_profile = ink.mean(axis=1)
    trim_top = _find_outer_trim(
        row_profile,
        max_trim=cfg.max_trim_px,
        gap_min=cfg.gap_min_px,
        ink_thr=cfg.ink_row_frac_thr,
        outer_band_max=cfg.outer_band_max_px,
    )
    trim_bot = _find_outer_trim(
        row_profile[::-1],
        max_trim=cfg.max_trim_px,
        gap_min=cfg.gap_min_px,
        ink_thr=cfg.ink_row_frac_thr,
        outer_band_max=cfg.outer_band_max_px,
    )

    trim_left = 0
    trim_right = 0
    if cfg.trim_sides == "tblr":
        col_profile = ink.mean(axis=0)
        trim_left = _find_outer_trim(
            col_profile,
            max_trim=cfg.max_trim_px,
            gap_min=cfg.gap_min_px,
            ink_thr=cfg.ink_row_frac_thr,
            outer_band_max=cfg.outer_band_max_px,
        )
        trim_right = _find_outer_trim(
            col_profile[::-1],
            max_trim=cfg.max_trim_px,
            gap_min=cfg.gap_min_px,
            ink_thr=cfg.ink_row_frac_thr,
            outer_band_max=cfg.outer_band_max_px,
        )

    nx1 = float(x1 + trim_left)
    ny1 = float(y1 + trim_top)
    nx2 = float(x2 - trim_right)
    ny2 = float(y2 - trim_bot)
    if nx2 <= nx1 + 8 or ny2 <= ny1 + 8:
        return list(box), {"top": 0, "bottom": 0, "left": 0, "right": 0}
    return [nx1, ny1, nx2, ny2], {
        "top": trim_top,
        "bottom": trim_bot,
        "left": trim_left,
        "right": trim_right,
    }


def wbt(
    image: np.ndarray, detection: Box, cfg: WBTConfig
) -> tuple[Box, dict[str, int]]:
    """Apply WBT directly to a `Box` detection."""
    new_bbox, stats = trim_box_wbt(image, detection.bbox, cfg)
    return replace(detection, bbox=new_bbox), stats
