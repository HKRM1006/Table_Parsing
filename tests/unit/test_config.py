"""Unit tests for `src.config` schema, loader, env expansion, and frozen presets."""

import json
from pathlib import Path

import pytest

from src.config import (
    Box,
    Cell,
    EvalConfig,
    TextLine,
    get_weight_ref,
    load_config,
    load_frozen_presets,
    load_registry,
)


@pytest.mark.unit
def test_default_preset_is_e2e_final() -> None:
    cfg = load_config()
    assert isinstance(cfg, EvalConfig)
    assert cfg.td_conf == 0.5
    assert cfg.td_iou == 0.5
    assert cfg.td_imgsz == 640
    assert cfg.td_fusion == {
        "method": "median",
        "iou_thr": 0.8,
        "s_min": 0.1,
        "scales": [640, 800, 960],
    }
    assert cfg.padding == 3
    assert cfg.seed == 42
    assert cfg.tsr_thresholds == {
        "table": 0.5,
        "table column": 0.5,
        "table column header": 0.5,
        "table projected row header": 0.5,
        "table row": 0.5,
        "table spanning cell": 0.5,
    }


@pytest.mark.unit
def test_env_expansion_and_dotted_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PT1M_ROOT", "custom/pt1m")
    cfg = load_config(
        preset="T0",
        overrides=["device=cuda", "td_conf=0.4", "tsr_thresholds.table=0.7"],
    )
    assert cfg.pt1m_root == Path("custom/pt1m")
    assert cfg.device == "cuda"
    assert cfg.td_conf == 0.4
    assert cfg.tsr_thresholds is not None
    assert cfg.tsr_thresholds["table"] == 0.7


@pytest.mark.unit
def test_all_frozen_presets_validate() -> None:
    presets = load_frozen_presets()
    assert {
        "T0",
        "T1",
        "T2",
        "T4",
        "S0",
        "S1_ocr",
        "E2E_baseline",
        "E2E_final",
        "R2_T1a_WBT",
        "R2_O1_CLSA",
    }.issubset(presets)
    for name in presets:
        cfg = load_config(preset=name)
        assert isinstance(cfg, EvalConfig)


@pytest.mark.unit
def test_frozen_presets_match_dacn_frozen_configs() -> None:
    dacn_frozen = Path(r"d:\DACN\results\frozen_configs.json")
    if not dacn_frozen.is_file():
        pytest.skip("DACN reference repo not mounted")
    ref = json.loads(dacn_frozen.read_text(encoding="utf-8"))
    for key, preset in [
        ("T0", "T0"),
        ("T1", "T1"),
        ("T4", "T4"),
        ("S0", "S0"),
        ("S1_ocr", "S1_ocr"),
    ]:
        expected = ref[key]["selection"]["config"]
        cfg = load_config(preset=preset)
        assert cfg.td_conf == expected["td_conf"]
        assert cfg.td_iou == expected["td_iou"]
        assert cfg.td_imgsz == expected["td_imgsz"]
        assert cfg.td_fusion == expected["td_fusion"]
        assert cfg.td_refine == expected["td_refine"]
        assert cfg.tsr_grid == expected["tsr_grid"]
        assert cfg.padding == expected["padding"]
        assert cfg.seed == expected["seed"]


@pytest.mark.unit
def test_weight_registry_and_shared_types() -> None:
    reg = load_registry()
    assert reg.default_preset == "E2E_final"
    yolo = get_weight_ref("yolo26n")
    assert yolo.path == Path("Note/best.pt")
    box = Box([0.0, 0.0, 10.0, 20.0], 0.9, frame="page")
    line = TextLine([1.0, 2.0, 5.0, 8.0], "hello", 0.99, frame="crop")
    cell = Cell(0, 0, 1, 1, [0.0, 0.0, 10.0, 10.0], "hello", 0.99, False, frame="crop")
    assert box.frame == "page"
    assert line.frame == "crop"
    assert cell.frame == "crop"
