"""Test ledger enforcement for locked test splits (no hash checks)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    """Read all recorded locked-test runs from `test_ledger.jsonl`."""
    if not ledger_path.is_file():
        return []
    return [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def reserve_test_run(
    ledger_path: Path,
    *,
    preset: str,
    manifest: str,
    run_id: str,
    purpose: str,
) -> dict[str, Any]:
    """Append a locked-test entry to `test_ledger.jsonl`, rejecting duplicates."""
    existing = read_ledger(ledger_path)
    for row in existing:
        if row.get("preset") == preset and row.get("manifest") == manifest:
            raise RuntimeError(
                f"Locked test evaluation already recorded for "
                f"(preset={preset}, manifest={manifest}) "
                f"in run_id={row.get('run_id')} ({row.get('purpose')})."
            )
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "manifest": manifest,
        "run_id": run_id,
        "purpose": purpose,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entry) + "\n")
    return entry
