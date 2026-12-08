"""Pure GitHub-flavored Markdown pipe-table reconstruction from structured cells.

Span handling policies:
- `repeat`: repeat spanning cell text across covered grid cells.
- `blank`: place text in top-left cell and leave covered cells empty.
- `html_fallback`: emit HTML via `cells_to_html` and return `["MARKDOWN_SPAN_FALLBACK"]`.

Newlines inside cells (`\\r\\n`, `\\r`, `\\n`) are normalized to `<br>`, and
HTML/Markdown special characters (`<`, `>`, `&`, `\\`, `|`) are escaped.
"""

from collections.abc import Sequence
from html import escape
from typing import Literal

from src.config.types import Cell

from .html import cells_to_html

SpanPolicy = Literal["repeat", "blank", "html_fallback"]
HeaderPolicy = Literal["join", "first_row"]


def cells_to_markdown(
    cells: Sequence[Cell],
    n_rows: int,
    n_cols: int,
    span_policy: SpanPolicy = "repeat",
    header_policy: HeaderPolicy = "join",
) -> tuple[str, list[str]]:
    if span_policy not in {"repeat", "blank", "html_fallback"}:
        raise ValueError("Invalid Markdown span policy")
    if header_policy not in {"join", "first_row"}:
        raise ValueError("Invalid Markdown header policy")
    if span_policy == "html_fallback" and any(
        cell.rowspan > 1 or cell.colspan > 1 for cell in cells
    ):
        return cells_to_html(list(cells), include_text=True), ["MARKDOWN_SPAN_FALLBACK"]
    if not n_rows or not n_cols:
        return "", []

    grid = [[""] * n_cols for _ in range(n_rows)]
    heading = set()
    for cell in cells:
        if not (
            0 <= cell.row < cell.row + cell.rowspan <= n_rows
            and 0 <= cell.col < cell.col + cell.colspan <= n_cols
        ):
            raise ValueError("Cell is outside the Markdown table")
        value = _text(cell.text)
        for row in range(cell.row, cell.row + cell.rowspan):
            if cell.is_header:
                heading.add(row)
            for col in range(cell.col, cell.col + cell.colspan):
                if span_policy != "blank" or (row, col) == (cell.row, cell.col):
                    grid[row][col] = value
    headers = sorted(heading)
    if not headers:
        top = [""] * n_cols
    elif header_policy == "first_row":
        top = grid[headers[0]]
    else:
        top = [
            " / ".join(grid[row][col] for row in headers if grid[row][col])
            for col in range(n_cols)
        ]
    rows = [
        top,
        ["---"] * n_cols,
        *(row for i, row in enumerate(grid) if i not in heading),
    ]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows), []


def _text(value: str) -> str:
    normalized = value.strip().replace("\r\n", "\n").replace("\r", "\n")
    return (
        escape(normalized, quote=False)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", "<br>")
    )
