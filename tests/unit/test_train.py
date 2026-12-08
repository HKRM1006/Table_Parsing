"""CPU unit tests for `src.train` (ALE label expansion, sampling, COCO target, run_meta)."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.preprocessing import ObjectAnnotation, StructureSample
from src.train import (
    coco_target,
    epoch_order,
    expand_label,
    seed_everything,
    write_run_meta,
    write_yolo_data_yaml,
)


@pytest.mark.unit
def test_expand_label_clamping_and_validation() -> None:
    assert expand_label([10.0, 20.0, 50.0, 60.0], (100, 100), 8) == [
        2.0,
        12.0,
        58.0,
        68.0,
    ]
    assert expand_label([2.0, 3.0, 98.0, 99.0], (100, 100), 10) == [
        0.0,
        0.0,
        100.0,
        100.0,
    ]
    with pytest.raises(ValueError):
        expand_label([10.0, 20.0, 50.0, 60.0], (100, 100), -1)


@pytest.mark.unit
def test_tsr_sampling_and_coco_target() -> None:
    order1 = epoch_order(16, seed=42)
    order2 = epoch_order(16, seed=42)
    assert order1 == order2
    assert sorted(order1) == list(range(16))

    weighted = epoch_order(16, seed=42, weights=[4, 1] * 8)
    assert len(weighted) == 16

    sample = StructureSample(
        np.zeros((100, 200, 3), dtype=np.uint8),
        [ObjectAnnotation("table", [10.0, 20.0, 190.0, 90.0])],
        [],
        (200, 100),
    )
    target = coco_target(sample, 7, {"table": 0})
    assert target["image_id"] == 7
    assert target["annotations"][0]["bbox"] == [10.0, 20.0, 180.0, 70.0]
    assert target["annotations"][0]["area"] == 180.0 * 70.0


@pytest.mark.unit
def test_run_meta_and_yolo_yaml(tmp_path: Path) -> None:
    seed_everything(42)
    meta_path = write_run_meta(tmp_path / "run1", {"task": "unit_test", "seed": 42})
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert data["task"] == "unit_test"
    assert data["seed"] == 42
    assert "timestamp_utc" in data

    yaml_path = write_yolo_data_yaml(tmp_path / "ds", tmp_path / "data.yaml")
    assert "table rotated" in yaml_path.read_text(encoding="utf-8")
