"""Unit and equivalence tests for `src.models` (`td.py`, `tsr.py`, `ocr.py`)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from src.config import StructureResult, TextLine
from src.models import (
    CLASS_THRESHOLDS,
    TEXT_DETECTION_MODEL,
    TEXT_RECOGNITION_MODEL,
    OCRCache,
    PaddleOCRBackend,
    postprocess,
)


@pytest.mark.unit
def test_models_directory_has_strictly_three_modules() -> None:
    models_dir = Path("src/models")
    py_files = sorted(
        p.name for p in models_dir.glob("*.py") if p.name != "__init__.py"
    )
    assert py_files == ["ocr.py", "td.py", "tsr.py"]


@pytest.mark.unit
def test_tsr_postprocess_and_dacn_equivalence() -> None:
    objects = [
        {"label": "table", "bbox": [0.0, 0.0, 200.0, 100.0], "score": 0.99},
        {"label": "table row", "bbox": [0.0, 0.0, 200.0, 50.0], "score": 0.98},
        {"label": "table row", "bbox": [0.0, 50.0, 200.0, 100.0], "score": 0.97},
        {"label": "table column", "bbox": [0.0, 0.0, 100.0, 100.0], "score": 0.96},
        {"label": "table column", "bbox": [100.0, 0.0, 200.0, 100.0], "score": 0.95},
        {
            "label": "table column header",
            "bbox": [0.0, 0.0, 200.0, 50.0],
            "score": 0.94,
        },
    ]
    res = postprocess(objects, CLASS_THRESHOLDS)
    assert isinstance(res, StructureResult)
    assert res.n_rows == 2
    assert res.n_cols == 2
    assert len(res.cells) == 4
    assert res.frame == "crop"

    dacn_root = Path(r"d:\DACN")
    if (dacn_root / "scr").is_dir():
        sys.path.insert(0, str(dacn_root))
        try:
            from scr.structure.tatr import postprocess as old_postprocess

            old = old_postprocess(objects, CLASS_THRESHOLDS)
            assert res.n_rows == old.n_rows
            assert res.n_cols == old.n_cols
            assert res.cells == old.cells
            assert res.scores == old.scores
        finally:
            sys.path.remove(str(dacn_root))


@pytest.mark.unit
def test_ocr_cache_hit(tmp_path: Path) -> None:
    assert TEXT_DETECTION_MODEL == "PP-OCRv6_tiny_det"
    assert TEXT_RECOGNITION_MODEL == "PP-OCRv6_tiny_rec"
    cache = OCRCache(tmp_path, "cpu", "en", 16)
    img = np.full((32, 64, 3), 240, dtype=np.uint8)

    calls = 0

    def fake_backend(images: list[np.ndarray]) -> list[list[TextLine]]:
        nonlocal calls
        calls += 1
        return [
            [TextLine([2.0, 4.0, 30.0, 18.0], "Total", 0.98, frame="crop")]
            for _ in images
        ]

    first = cache.predict([img], fake_backend)
    second = cache.predict([img], fake_backend)
    assert calls == 1
    assert first == second
    assert first[0][0].text == "Total"
    assert first[0][0].frame == "crop"


@pytest.mark.unit
def test_ocr_rejects_non_english() -> None:
    with pytest.raises(ValueError, match="English"):
        PaddleOCRBackend(lang="vi")
