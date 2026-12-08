"""Shared training utilities: seeding and `run_meta.json` logging."""

import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_run_meta(out_dir: Path, payload: dict[str, Any]) -> Path:
    """Write standardized `run_meta.json` inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **payload,
    }
    target = out_dir / "run_meta.json"
    target.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return target
