"""Pure HTML table reconstruction from structured cells."""

from collections import defaultdict
from collections.abc import Iterable
from html import escape

from src.config.types import Cell


def cells_to_html(cells: Iterable[Cell], include_text: bool = True) -> str:
    rows: dict[int, list[Cell]] = defaultdict(list)
    row_count = 0
    for cell in cells:
        rows[cell.row].append(cell)
        row_count = max(row_count, cell.row + cell.rowspan)

    markup = ["<table>"]
    for row in range(row_count):
        markup.append("<tr>")
        for cell in sorted(rows[row], key=lambda item: item.col):
            tag = "th" if cell.is_header else "td"
            attrs = ""
            if cell.rowspan > 1:
                attrs += f' rowspan="{cell.rowspan}"'
            if cell.colspan > 1:
                attrs += f' colspan="{cell.colspan}"'
            text = escape(cell.text, quote=False) if include_text else ""
            markup.append(f"<{tag}{attrs}>{text}</{tag}>")
        markup.append("</tr>")
    markup.append("</table>")
    return "".join(markup)
