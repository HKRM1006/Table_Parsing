"""Unit tests for thin CLI entry point `main.py`."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from main import build_parser, main


@pytest.mark.unit
def test_cli_subcommands_parse() -> None:
    parser = build_parser()
    args = parser.parse_args(["parse", "--image", "a.jpg", "--out", "out"])
    assert args.command == "parse"
    assert args.preset == "E2E_final"

    args2 = parser.parse_args(["reproduce", "S0_ocr", "--quick"])
    assert args2.command == "reproduce"
    assert args2.quick is True

    args3 = parser.parse_args(["train", "td", "--out", "out", "--delta", "8"])
    assert args3.command == "train"
    assert args3.target == "td"


@pytest.mark.unit
def test_cli_postprocess_wbt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img_path = tmp_path / "page.png"
    page = np.full((100, 120, 3), 255, dtype=np.uint8)
    page[30:70, 20:100] = 0
    Image.fromarray(page).save(img_path)

    main(
        [
            "postprocess",
            "--method",
            "wbt",
            "--image",
            str(img_path),
            "--bbox",
            "10,10,110,90",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["bbox"]) == 4
    assert "stats" in payload
