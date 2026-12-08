"""Apply fixed stress conditions to a PubTables-1M structure sample."""

from dataclasses import replace
from typing import get_args

import numpy as np

from src.config.types import DiagnosticTableResult, StressCondition, TableResult
from src.preprocessing.augmentation.geometry import project_box, rotate
from src.preprocessing.augmentation.line_removal import remove_lines
from src.preprocessing.augmentation.pipeline import augmentation_seed
from src.preprocessing.augmentation.scan_noise import scan_noise
from src.preprocessing.pubtables import StructureSample

Stress = StressCondition
ANGLES = {"skew_1": 1, "skew_2": 2, "skew_3": 3, "skew_5": 5}


def apply_stress(
    sample: StructureSample, sample_id: str, condition: StressCondition, base_seed: int
) -> tuple[StructureSample, dict]:
    if condition not in get_args(StressCondition):
        raise ValueError(f"Unknown stress condition: {condition}")
    seed = augmentation_seed(sample_id, condition, 0, base_seed)
    rng = np.random.default_rng(seed)
    transforms = []
    image, objects, words = sample.image, sample.objects, sample.words
    if condition in {"borderless_A", "combined"}:
        image, params = remove_lines(image, objects, words, "all")
        transforms.append({"operation": "line_removal", **params})
    elif condition == "borderless_B":
        image, params = remove_lines(
            image,
            objects,
            words,
            "all",
            kernel_divisor=24,
            min_kernel=23,
            inpaint="navier_stokes",
        )
        transforms.append({"operation": "line_removal", **params})
    if condition in ANGLES:
        direction_seed = augmentation_seed(sample_id, "skew_sign", 0, base_seed)
        angle = ANGLES[condition] * (1 if direction_seed % 2 else -1)
    else:
        angle = float(rng.uniform(-3, 3)) if condition == "combined" else 0.0
    if angle:
        image, objects, words, params = rotate(image, objects, words, angle)
        transforms.append({"operation": "rotate", **params})
    if condition in {"noise", "combined"}:
        image, effects = scan_noise(image, rng)
        transforms.extend({"operation": "scan", **effect} for effect in effects)
    height, width = image.shape[:2]
    return StructureSample(image, objects, words, (width, height)), {
        "condition": condition,
        "seed": seed,
        "frame": "crop",
        "transforms": transforms,
    }


def project_reference(
    table: TableResult, transform: dict, size: tuple[int, int]
) -> TableResult:
    matrix = np.asarray(transform["matrix"])

    def bbox(box: list[float]) -> list[float]:
        return project_box(box, matrix, size)[0]

    extra = {}
    if isinstance(table, DiagnosticTableResult):
        extra = {
            "crop_bbox": bbox(table.crop_bbox),
            "ocr_lines": [
                {**line, "bbox": bbox(line["bbox"])} for line in table.ocr_lines
            ],
        }
    return replace(
        table,
        table_bbox=bbox(table.table_bbox),
        cells=[replace(cell, bbox=bbox(cell.bbox)) for cell in table.cells],
        **extra,
    )
