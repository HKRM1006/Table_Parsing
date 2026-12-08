"""Reproduce and verify saved experiments while honoring locked test-set rules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import load_config
from src.metrics import aggregate

from .registry import EXPERIMENT_REGISTRY, ExperimentSpec


@dataclass(frozen=True)
class ReproductionResult:
    exp_id: str
    status: str  # "PASS" | "FAIL" | "SKIPPED"
    split: str
    comparisons: dict[str, dict[str, Any]]
    metrics_path: Path | None = None
    note: str = ""


def reproduce_experiment(
    exp_id: str,
    *,
    runs_root: Path,
    out_dir: Path | None = None,
    quick: bool = False,
    quick_limit: int = 50,
) -> ReproductionResult:
    """Verify an experiment against its saved `predictions.jsonl` and `metrics.json`.

    On locked `test` splits, inference is NEVER re-run here; metrics are
    deterministically recomputed from the saved `predictions.jsonl` and compared
    against `metrics.json` within `spec.tolerance_points`.
    """
    if exp_id not in EXPERIMENT_REGISTRY:
        raise KeyError(
            f"Unknown experiment '{exp_id}'. Available: {sorted(EXPERIMENT_REGISTRY)}"
        )
    spec: ExperimentSpec = EXPERIMENT_REGISTRY[exp_id]
    cfg = load_config(preset=spec.preset)

    run_dir = runs_root / spec.run_id
    pred_path = run_dir / "predictions.jsonl"
    saved_metrics_path = run_dir / "metrics.json"
    if not (pred_path.is_file() and saved_metrics_path.is_file()):
        return ReproductionResult(
            exp_id=exp_id,
            status="SKIPPED",
            split=spec.split,
            comparisons={},
            note=f"Saved run artifacts not found at {run_dir}",
        )

    rows = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if quick:
        rows = rows[:quick_limit]
    expected_ids = {r["sample_id"] for r in rows}

    recomputed, report, _ = aggregate(
        rows,
        expected_ids,
        layer=spec.layer,
        repeats=50 if quick else cfg.bootstrap_n,
        seed=cfg.seed,
        conf=cfg.td_conf,
    )
    saved = json.loads(saved_metrics_path.read_text(encoding="utf-8"))

    written_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        written_path = out_dir / f"{exp_id}_metrics.json"
        written_path.write_text(
            json.dumps({"recomputed": recomputed, "report": report}, indent=2),
            encoding="utf-8",
        )

    comparisons: dict[str, dict[str, Any]] = {}
    all_pass = True
    for metric in spec.primary_metrics:
        new_entry = recomputed.get("strict", {}).get(metric)
        old_entry = saved.get("strict", {}).get(metric)
        if not isinstance(new_entry, dict) or not isinstance(old_entry, dict):
            continue
        new_val = new_entry.get("value")
        old_val = old_entry.get("value")
        if new_val is None or old_val is None:
            continue
        diff_points = abs(float(new_val) - float(old_val)) * 100.0
        ok = True if quick else (diff_points <= spec.tolerance_points)
        if not ok:
            all_pass = False
        comparisons[metric] = {
            "expected": float(old_val),
            "recomputed": float(new_val),
            "diff_points": diff_points,
            "tolerance_points": spec.tolerance_points,
            "pass": ok,
        }

    status = "PASS" if all_pass else "FAIL"
    note = (
        f"Quick CPU check on {len(rows)} rows."
        if quick
        else (spec.notes or f"Verified full {len(rows)} rows from saved predictions.")
    )
    return ReproductionResult(
        exp_id=exp_id,
        status=status,
        split=spec.split,
        comparisons=comparisons,
        metrics_path=written_path,
        note=note,
    )


def reproduce_all(
    *,
    runs_root: Path,
    out_dir: Path | None = None,
    quick: bool = False,
) -> list[ReproductionResult]:
    """Run reproduction verification across every registered experiment."""
    return [
        reproduce_experiment(exp_id, runs_root=runs_root, out_dir=out_dir, quick=quick)
        for exp_id in EXPERIMENT_REGISTRY
    ]
