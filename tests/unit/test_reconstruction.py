"""Character-exact golden and edge-case tests for `src.reconstruction`."""

import sys
from pathlib import Path

import pytest

from src.config import Cell
from src.reconstruction import cells_to_html, cells_to_markdown


def _edge_case_cells() -> list[Cell]:
    return [
        Cell(0, 0, 2, 1, [0, 0, 50, 40], "Metric\n(A & B)", is_header=True),
        Cell(0, 1, 1, 2, [50, 0, 150, 20], "Score | <100>", is_header=True),
        Cell(1, 1, 1, 1, [50, 20, 100, 40], "Dev\\A", is_header=True),
        Cell(1, 2, 1, 1, [100, 20, 150, 40], "Dev\\B", is_header=True),
        Cell(2, 0, 1, 1, [0, 40, 50, 60], "TEDS-S"),
        Cell(2, 1, 1, 1, [50, 40, 100, 60], ""),
        Cell(2, 2, 1, 1, [100, 40, 150, 60], "0.98\r\n±0.01"),
    ]


@pytest.mark.unit
def test_html_edge_cases() -> None:
    cells = _edge_case_cells()
    html = cells_to_html(cells, include_text=True)
    assert html == (
        "<table>"
        '<tr><th rowspan="2">Metric\n(A &amp; B)</th>'
        '<th colspan="2">Score | &lt;100&gt;</th></tr>'
        "<tr><th>Dev\\A</th><th>Dev\\B</th></tr>"
        "<tr><td>TEDS-S</td><td></td><td>0.98\r\n±0.01</td></tr>"
        "</table>"
    )
    html_struct = cells_to_html(cells, include_text=False)
    assert "TEDS-S" not in html_struct
    assert 'rowspan="2"' in html_struct
    assert 'colspan="2"' in html_struct


@pytest.mark.unit
def test_markdown_edge_cases_and_policies() -> None:
    cells = _edge_case_cells()
    md_repeat, w1 = cells_to_markdown(cells, 3, 3, span_policy="repeat")
    assert w1 == []
    assert "Metric<br>(A &amp; B)" in md_repeat
    assert "Score \\| &lt;100&gt;" in md_repeat
    assert "Dev\\\\A" in md_repeat
    assert "0.98<br>±0.01" in md_repeat

    md_blank, w2 = cells_to_markdown(cells, 3, 3, span_policy="blank")
    assert w2 == []
    assert (
        "| Metric<br>(A &amp; B) | Score \\| &lt;100&gt; / Dev\\\\A | Dev\\\\B |"
        in md_blank
    )

    md_fb, w3 = cells_to_markdown(cells, 3, 3, span_policy="html_fallback")
    assert w3 == ["MARKDOWN_SPAN_FALLBACK"]
    assert md_fb == cells_to_html(cells, include_text=True)

    assert cells_to_markdown([], 0, 0) == ("", [])


@pytest.mark.unit
def test_reconstruction_character_exact_against_dacn() -> None:
    dacn_root = Path(r"d:\DACN")
    if not (dacn_root / "scr").is_dir():
        pytest.skip("DACN reference repo not mounted")
    sys.path.insert(0, str(dacn_root))
    try:
        from scr.pipeline.types import Cell as OldCell
        from scr.reconstruction.html import cells_to_html as old_html
        from scr.reconstruction.markdown import cells_to_markdown as old_md

        cells = _edge_case_cells()
        old_cells = [
            OldCell(
                c.row,
                c.col,
                c.rowspan,
                c.colspan,
                list(c.bbox),
                c.text,
                c.ocr_conf,
                c.is_header,
            )
            for c in cells
        ]
        assert cells_to_html(cells, True) == old_html(old_cells, True)
        assert cells_to_html(cells, False) == old_html(old_cells, False)
        for sp in ("repeat", "blank", "html_fallback"):
            for hp in ("join", "first_row"):
                assert cells_to_markdown(cells, 3, 3, sp, hp) == old_md(
                    old_cells, 3, 3, sp, hp
                )
    finally:
        sys.path.remove(str(dacn_root))
