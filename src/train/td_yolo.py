"""YOLO26n Table Detection training with Asymmetric Label Expansion (T2 / ALE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

from src.config import EvalConfig
from src.preprocessing.crop import bbox_area, intersect_bbox
from src.preprocessing.pubtables import parse_voc

from .common import seed_everything, write_run_meta

YOLO_CLASSES = {"table": 0, "table rotated": 1}


def expand_label(bbox: list[float], size: tuple[int, int], delta: int) -> list[float]:
    """Expand a page annotation in pixel xyxy by `delta` px before YOLO normalization."""
    width, height = size
    if delta < 0 or min(size) <= 0 or bbox_area(bbox) <= 0:
        raise ValueError("Invalid page annotation")
    left, top, right, bottom = bbox
    expanded = intersect_bbox(
        [left - delta, top - delta, right + delta, bottom + delta],
        [0, 0, width, height],
    )
    if bbox_area(expanded) <= 0:
        raise ValueError("Annotation outside page")
    return expanded


def voc_to_yolo_lines(xml_path: Path, delta: int = 0) -> list[str]:
    """Convert a PubTables-1M VOC XML file to YOLO normalized `cls cx cy w h` lines."""
    (width, height), objects = parse_voc(xml_path)
    lines: list[str] = []
    for obj in objects:
        if obj.label not in YOLO_CLASSES:
            continue
        x1, y1, x2, y2 = expand_label(obj.bbox, (width, height), delta)
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{YOLO_CLASSES[obj.label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def write_yolo_data_yaml(dataset_root: Path, out_yaml: Path) -> Path:
    """Write Ultralytics dataset YAML for PubTables-1M detection."""
    payload = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": {0: "table", 1: "table rotated"},
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_yaml


def train_yolo_ale(
    cfg: EvalConfig,
    data_yaml: Path,
    out_dir: Path,
    *,
    base_weights: str | Path = "yolo26n.pt",
    delta: int = 0,
    epochs: int = 10,
    batch: int = 128,
    imgsz: int | None = None,
    resume: bool = False,
) -> Path:
    """Fine-tune YOLO26n with ALE (`delta` px) and record `run_meta.json`."""
    seed_everything(cfg.seed)
    target_imgsz = cfg.td_imgsz if imgsz is None else imgsz
    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_meta(
        out_dir,
        {
            "task": "train_td_yolo_ale",
            "seed": cfg.seed,
            "delta": delta,
            "epochs": epochs,
            "batch": batch,
            "imgsz": target_imgsz,
            "device": cfg.device,
            "base_weights": str(base_weights),
            "resume": resume,
        },
    )
    model = YOLO(str(base_weights))
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": target_imgsz,
        "batch": batch,
        "device": cfg.device,
        "seed": cfg.seed,
        "project": str(out_dir),
        "name": "training",
        "exist_ok": True,
        "resume": resume,
    }
    model.train(**train_kwargs)
    return out_dir / "training" / "weights" / "best.pt"
