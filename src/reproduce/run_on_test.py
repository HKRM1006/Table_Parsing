"""Guarded entry point for running NEW inference on a locked test split via `test_ledger.jsonl`."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import load_config

from .ledger import reserve_test_run


def run_locked_test(
    preset: str,
    manifest_path: Path,
    ledger_path: Path,
    purpose: str,
) -> dict[str, Any]:
    """Validate preset and reserve `(preset, manifest)` in `test_ledger.jsonl`."""
    load_config(preset=preset)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{preset}"
    return reserve_test_run(
        ledger_path,
        preset=preset,
        manifest=manifest_path.name,
        run_id=run_id,
        purpose=purpose,
    )
