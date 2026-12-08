"""CPU unit tests for `src.pipeline.TablePipeline` using fake models."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import Box, StructureResult, TextLine, load_config
from src.pipeline import TablePipeline


class _FakeTD:
    def predict(self, image: np.ndarray) -> list[Box]:
        del image
        return [Box([10.0, 10.0, 190.0, 110.0], 0.99, 0, "table", "page")]

    def predict_batch(
        self, images: list[np.ndarray], *, imgsz: int | None = None
    ) -> list[list[Box]]:
        del imgsz
        return [self.predict(img) for img in images]


class _FakeTSR:
    def predict(self, table_image: np.ndarray) -> StructureResult:
        h, w = table_image.shape[:2]
        return StructureResult(
            n_rows=2,
            n_cols=2,
            cells=[
                {
                    "row_nums": [0],
                    "column_nums": [0],
                    "bbox": [0.0, 0.0, w / 2, h / 2],
                    "column header": True,
                },
                {
                    "row_nums": [0],
                    "column_nums": [1],
                    "bbox": [w / 2, 0.0, float(w), h / 2],
                    "column header": True,
                },
                {
                    "row_nums": [1],
                    "column_nums": [0],
                    "bbox": [0.0, h / 2, w / 2, float(h)],
                    "column header": False,
                },
                {
                    "row_nums": [1],
                    "column_nums": [1],
                    "bbox": [w / 2, h / 2, float(w), float(h)],
                    "column header": False,
                },
            ],
            scores=[0.99, 0.98],
            objects=[],
            frame="crop",
        )

    def predict_batch(self, images: list[np.ndarray]) -> list[StructureResult]:
        return [self.predict(img) for img in images]


class _FakeOCR:
    def prepare(self, cell_rec: bool) -> None:
        del cell_rec

    def predict_batch(self, images: list[np.ndarray]) -> list[list[TextLine]]:
        out: list[list[TextLine]] = []
        for img in images:
            h, w = img.shape[:2]
            out.append(
                [
                    TextLine([5.0, 5.0, w / 2 - 5, h / 2 - 5], "Col A", 0.99, "crop"),
                    TextLine([w / 2 + 5, 5.0, w - 5, h / 2 - 5], "Col B", 0.98, "crop"),
                    TextLine([5.0, h / 2 + 5, w / 2 - 5, h - 5], "10", 0.97, "crop"),
                    TextLine([w / 2 + 5, h / 2 + 5, w - 5, h - 5], "20", 0.96, "crop"),
                ]
            )
        return out

    def close(self) -> None:
        pass


@pytest.mark.unit
def test_pipeline_end_to_end_cpu_with_fakes() -> None:
    cfg = load_config(preset="E2E_final", overrides=["device=cpu", "ocr_device=cpu"])
    pipe = TablePipeline(cfg)
    pipe.detector = _FakeTD()  # type: ignore[assignment]
    pipe.structure = _FakeTSR()  # type: ignore[assignment]
    pipe.ocr = _FakeOCR()  # type: ignore[assignment]

    page = np.full((140, 220, 3), 255, dtype=np.uint8)
    out = pipe.run(page)
    assert len(out.tables) == 1
    assert out.html == [
        "<table><tr><th>Col A</th><th>Col B</th></tr><tr><td>10</td><td>20</td></tr></table>"
    ]
    assert out.markdown == ["| Col A | Col B |\n| --- | --- |\n| 10 | 20 |"]
    assert out.tables[0].frame == "page"
    assert all(cell.frame == "page" for cell in out.tables[0].cells)
    pipe.close()
