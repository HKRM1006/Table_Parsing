"""Equivalence and unit tests for `src.metrics` (<= 1e-6 vs DACN saved runs)."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.metrics import (
    aggregate,
    attribute,
    bbox_iou,
    bootstrap_ci,
    cell_iou,
    content_metrics,
    holm,
    ocr_metrics,
    paired_bootstrap,
    shapley,
    teds,
)


@dataclass
class _Word:
    bbox: list[float]
    text: str


@pytest.mark.unit
def test_teds_and_structure_only() -> None:
    gt = "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>"
    pred_same = (
        "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    pred_diff_text = (
        "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>9</td></tr></table>"
    )
    assert teds(pred_same, gt, structure_only=False) == pytest.approx(1.0, abs=1e-6)
    assert teds(pred_diff_text, gt, structure_only=True) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < teds(pred_diff_text, gt, structure_only=False) < 1.0


@pytest.mark.unit
def test_cell_iou_and_ocr_metrics() -> None:
    boxes = [[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 20.0, 10.0]]
    res = cell_iou(boxes, boxes)
    assert res["cell_iou"] == pytest.approx(1.0, abs=1e-6)
    assert res["cell_f1@0.5"] == pytest.approx(1.0, abs=1e-6)
    assert bbox_iou([0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]) == pytest.approx(
        1.0 / 3.0, abs=1e-6
    )

    ocr = ocr_metrics("hello world", "hello  world")
    assert ocr["cer"] == pytest.approx(0.0, abs=1e-6)
    assert ocr["wer"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
def test_stats_and_shapley_and_td_content() -> None:
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n=500, seed=42)
    assert low <= 2.5 <= high
    p_low, p_high = paired_bootstrap([2.0, 3.0, 4.0], [1.0, 2.0, 3.0], n=200, seed=42)
    assert p_low == pytest.approx(1.0, abs=1e-6)
    assert p_high == pytest.approx(1.0, abs=1e-6)

    adj = holm({"T1": 0.01, "T2": 0.04}, ["T1", "T2", "T3", "T4"])
    assert adj["T1"] == pytest.approx(0.04, abs=1e-6)
    assert adj["T2"] == pytest.approx(0.12, abs=1e-6)

    combos = {
        "GGG": 1.0,
        "PGG": 0.8,
        "GPG": 0.9,
        "GGP": 0.95,
        "PPG": 0.7,
        "PGP": 0.75,
        "GPP": 0.85,
        "PPP": 0.65,
    }
    phi = shapley(combos)
    assert sum(phi.values()) == pytest.approx(0.35, abs=1e-6)
    attr = attribute([combos, combos], n_bootstrap=100, seed=42)
    assert attr["sanity"]["pass"] is True

    words = [
        _Word([10.0, 10.0, 30.0, 20.0], "col1"),
        _Word([40.0, 10.0, 60.0, 20.0], "col2"),
    ]
    cm = content_metrics([5.0, 5.0, 65.0, 25.0], [8.0, 8.0, 62.0, 22.0], words, tau=2.0)
    assert cm["td_pass"] is True
    assert cm["clean"] is True
    assert cm["complete"] is True


@pytest.mark.unit
def test_equivalence_against_dacn_saved_run() -> None:
    """Recompute L2 metrics from a saved DACN predictions.jsonl and match within 1e-6."""
    run_dir = Path(r"d:\DACN\runs\20261205T060440_5e9afcb_72ff49")
    pred_path = run_dir / "predictions.jsonl"
    metrics_path = run_dir / "metrics.json"
    if not (pred_path.is_file() and metrics_path.is_file()):
        pytest.skip("DACN reference run not mounted")

    rows = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_ids = {r["sample_id"] for r in rows}
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    recomputed, report, _ = aggregate(
        rows,
        expected_ids,
        layer="L4",
        repeats=2000,
        seed=42,
    )
    assert report["n_manifest"] == len(expected_ids)
    for key in ("teds_s", "teds"):
        assert recomputed["strict"][key]["value"] == pytest.approx(
            saved["strict"][key]["value"], abs=1e-6
        )
        assert recomputed["ok_only"][key]["value"] == pytest.approx(
            saved["ok_only"][key]["value"], abs=1e-6
        )
