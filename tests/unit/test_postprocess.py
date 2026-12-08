"""Unit and golden equivalence tests for `src.postprocess`."""

import sys
from pathlib import Path

import numpy as np
import pytest

from src.config import Box, Cell, TextLine
from src.postprocess import (
    CLSAConfig,
    PPAHRConfig,
    WBTConfig,
    assign_lines,
    cbr,
    clsa,
    oef,
    preprocess_for_tsr,
    select_max_size,
    trim_box_wbt,
    wgr,
)


@pytest.mark.unit
def test_assign_and_clsa() -> None:
    cells = [
        Cell(0, 0, 1, 1, [0.0, 0.0, 50.0, 20.0]),
        Cell(0, 1, 1, 1, [50.0, 0.0, 100.0, 20.0]),
    ]
    lines = [
        TextLine([5.0, 4.0, 40.0, 16.0], "Hello", 0.95),
        TextLine([55.0, 4.0, 90.0, 16.0], "World", 0.90),
    ]
    warnings = assign_lines(cells, lines)
    assert warnings == []
    assert cells[0].text == "Hello"
    assert cells[1].text == "World"

    cells2 = [
        Cell(0, 0, 1, 1, [0.0, 0.0, 50.0, 20.0]),
        Cell(0, 1, 1, 1, [50.0, 0.0, 100.0, 20.0]),
    ]
    wide_line = [TextLine([5.0, 4.0, 95.0, 16.0], "Alpha Beta", 0.92)]
    w2, diag = clsa(cells2, wide_line, CLSAConfig())
    assert w2 == []
    assert diag["n_lines_split"] == 1
    assert cells2[0].text == "Alpha"
    assert cells2[1].text == "Beta"


@pytest.mark.unit
def test_cbr_oef_wgr_wbt_ppahr() -> None:
    page = np.full((120, 200, 3), 255, dtype=np.uint8)
    page[30:90, 40:160] = 0
    page[35:85, 45:155] = 255
    page[45:55, 55:145] = 20

    det = Box([25.0, 20.0, 175.0, 100.0], 0.95, 0, "table", "page")
    refined = cbr(
        page,
        det,
        max_expand=8,
        max_shrink=16,
        margin=0,
        dilate_h_ratio=0.8,
        gap_ratio=2.5,
        mode="snap_in",
    )
    assert refined.bbox[0] >= det.bbox[0]

    fused = oef(
        [
            [Box([10.0, 10.0, 100.0, 100.0], 0.9, 0)],
            [Box([12.0, 12.0, 102.0, 102.0], 0.85, 0)],
            [Box([14.0, 14.0, 104.0, 104.0], 0.8, 0)],
        ],
        (200, 200),
        method="median",
        iou_thr=0.8,
        s_min=0.1,
    )
    assert len(fused) == 1
    assert fused[0].bbox == pytest.approx([12.0, 12.0, 102.0, 102.0])

    trimmed, trim_stats = trim_box_wbt(
        page, [20.0, 15.0, 180.0, 105.0], WBTConfig(trim_sides="tblr")
    )
    assert trimmed[0] >= 20.0 and trimmed[1] >= 15.0
    assert isinstance(trim_stats["top"], int)

    objects = [
        {"label": "table", "bbox": [0.0, 0.0, 200.0, 100.0], "score": 0.99},
        {"label": "table column", "bbox": [0.0, 0.0, 96.0, 100.0], "score": 0.95},
        {"label": "table column", "bbox": [96.0, 0.0, 200.0, 100.0], "score": 0.95},
    ]
    word_boxes = [[10.0, 10.0, 80.0, 20.0], [120.0, 10.0, 180.0, 20.0]]
    new_objs, counts = wgr(
        objects,
        word_boxes,
        variant="cols",
        min_gap=10,
        snap_tol=16,
        straddle_frac=0.5,
        split_h_ratio=1.5,
        on_conflict="keep",
    )
    assert counts["snapped"] == 1
    assert len(new_objs) == 3

    pp_img, pp_meta = preprocess_for_tsr(page, PPAHRConfig())
    assert pp_img.ndim == 3
    assert "noise_score" in pp_meta
    assert (
        select_max_size(np.zeros((1000, 400, 3), dtype=np.uint8), PPAHRConfig()) == 1400
    )


@pytest.mark.unit
def test_postprocess_matches_dacn_golden() -> None:
    dacn_root = Path(r"d:\DACN")
    if not (dacn_root / "scr").is_dir():
        pytest.skip("DACN reference repo not mounted")
    sys.path.insert(0, str(dacn_root))
    try:
        from scr.detection.yolo_td import Detection as OldDet
        from scr.exp_r2.wbt_td import WBTConfig as OldWBTConfig
        from scr.exp_r2.wbt_td import trim_box_wbt as old_wbt
        from scr.structure.grid_refine import refine_grid as old_wgr
        from scr.td.fusion import fuse as old_fuse
        from scr.td.refine import refine as old_cbr

        page = np.full((120, 200, 3), 255, dtype=np.uint8)
        page[30:90, 40:160] = 0
        page[35:85, 45:155] = 255
        page[45:55, 55:145] = 20

        kwargs = {
            "max_expand": 8,
            "max_shrink": 16,
            "margin": 0,
            "dilate_h_ratio": 0.8,
            "gap_ratio": 2.5,
            "mode": "snap_in",
        }
        new_cbr = cbr(page, Box([25.0, 20.0, 175.0, 100.0], 0.95, 0), **kwargs)
        old_cbr_res = old_cbr(
            page, OldDet([25.0, 20.0, 175.0, 100.0], 0.95, 0), **kwargs
        )
        assert new_cbr.bbox == old_cbr_res.bbox

        for method in ("median", "outer_edge", "none"):
            nf = oef(
                [
                    [Box([10.0, 10.0, 100.0, 100.0], 0.9, 0)],
                    [Box([12.0, 12.0, 102.0, 102.0], 0.85, 0)],
                ],
                (200, 200),
                method=method,
                iou_thr=0.8,
                s_min=0.1,
            )
            of = old_fuse(
                [
                    [OldDet([10.0, 10.0, 100.0, 100.0], 0.9, 0)],
                    [OldDet([12.0, 12.0, 102.0, 102.0], 0.85, 0)],
                ],
                (200, 200),
                method=method,
                iou_thr=0.8,
                s_min=0.1,
            )
            assert [b.bbox for b in nf] == [b.bbox for b in of]

        assert trim_box_wbt(
            page, [20.0, 15.0, 180.0, 105.0], WBTConfig(trim_sides="tblr")
        ) == (
            old_wbt(page, [20.0, 15.0, 180.0, 105.0], OldWBTConfig(trim_sides="tblr"))
        )

        objects = [
            {"label": "table", "bbox": [0.0, 0.0, 200.0, 100.0], "score": 0.99},
            {"label": "table column", "bbox": [0.0, 0.0, 96.0, 100.0], "score": 0.95},
            {"label": "table column", "bbox": [96.0, 0.0, 200.0, 100.0], "score": 0.95},
        ]
        word_boxes = [[10.0, 10.0, 80.0, 20.0], [120.0, 10.0, 180.0, 20.0]]
        wgr_kw = {
            "variant": "both",
            "min_gap": 10,
            "snap_tol": 16,
            "straddle_frac": 0.5,
            "split_h_ratio": 1.5,
            "on_conflict": "keep",
        }
        assert wgr(objects, word_boxes, **wgr_kw) == old_wgr(
            objects, word_boxes, **wgr_kw
        )
    finally:
        sys.path.remove(str(dacn_root))
