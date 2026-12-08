"""Unit tests for `src.reproduce` (registry, ledger lock, and quick verification)."""

from pathlib import Path

import pytest

from src.reproduce import (
    EXPERIMENT_REGISTRY,
    read_ledger,
    reproduce_experiment,
    reserve_test_run,
    run_locked_test,
)


@pytest.mark.unit
def test_registry_has_core_experiments() -> None:
    for exp_id in (
        "T0",
        "T1",
        "T2",
        "T4",
        "S0",
        "S0_ocr",
        "S1_ocr",
        "E2E_baseline",
        "E2E_final",
        "R2_T1a_WBT",
    ):
        assert exp_id in EXPERIMENT_REGISTRY


@pytest.mark.unit
def test_ledger_blocks_duplicate_locked_test_runs(tmp_path: Path) -> None:
    ledger = tmp_path / "test_ledger.jsonl"
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("PMC1_0\nPMC2_1\n", encoding="utf-8")

    entry = run_locked_test("T0", manifest, ledger, "T0_test")
    assert entry["purpose"] == "T0_test"
    assert len(read_ledger(ledger)) == 1

    with pytest.raises(RuntimeError, match="already recorded"):
        run_locked_test("T0", manifest, ledger, "T0_test_duplicate")

    with pytest.raises(RuntimeError, match="already recorded"):
        reserve_test_run(
            ledger,
            preset=entry["preset"],
            manifest=entry["manifest"],
            run_id="dup",
            purpose="dup",
        )


@pytest.mark.unit
def test_reproduce_quick_on_dacn_saved_run(tmp_path: Path) -> None:
    dacn_runs = Path(r"d:\DACN\runs")
    if not dacn_runs.is_dir():
        pytest.skip("DACN saved runs not mounted")
    res = reproduce_experiment(
        "S0_ocr", runs_root=dacn_runs, out_dir=tmp_path, quick=True, quick_limit=20
    )
    assert res.status == "PASS"
    assert (tmp_path / "S0_ocr_metrics.json").is_file()
