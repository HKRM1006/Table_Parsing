"""Apply training augmentation presets to a PubTables-1M structure sample."""

import hashlib
import json
from typing import Literal

import numpy as np
from numpy.random import Generator

from src.preprocessing.augmentation.geometry import rotate
from src.preprocessing.augmentation.line_removal import LineMode, remove_lines
from src.preprocessing.augmentation.scan_noise import jpeg, scan_noise
from src.preprocessing.pubtables import StructureSample

Preset = Literal["orig", "A1_lines", "A2_noise", "A3_skew", "A4_combined"]
LINE_MODES: tuple[LineMode, ...] = ("all", "vertical_only", "keep_header_rule")


def augment(
    sample: StructureSample,
    sample_id: str,
    preset: Preset,
    replica: int,
    base_seed: int,
) -> tuple[StructureSample, dict]:
    if preset not in {"orig", "A1_lines", "A2_noise", "A3_skew", "A4_combined"}:
        raise ValueError(f"Unsupported training preset: {preset}")
    seed = augmentation_seed(sample_id, preset, replica, base_seed)
    rng = np.random.default_rng(seed)
    clean = preset == "orig" or rng.random() < 0.3
    meta = {
        "sample_id": sample_id,
        "aug_id": f"{sample_id}__{preset}__{replica}",
        "seed": seed,
        "preset": preset,
        "clean": clean,
        "frame": "crop",
        "transforms": [],
    }
    if clean:
        return sample, meta

    lines, skew, noise, compress = _choose_transforms(preset, rng)
    image, objects, words = sample.image, sample.objects, sample.words
    actions = meta["transforms"]
    if lines:
        mode = LINE_MODES[int(rng.choice(len(LINE_MODES), p=[0.4, 0.3, 0.3]))]
        image, params = remove_lines(image, objects, words, mode)
        actions.append({"operation": "line_removal", **params})
    if skew:
        lower, upper = (0.5, 3.0) if rng.random() < 0.9 else (3.0, 5.0)
        theta = float(rng.uniform(lower, upper)) * int(rng.choice([-1, 1]))
        image, objects, words, params = rotate(image, objects, words, theta)
        actions.append({"operation": "rotate", **params})
    if noise:
        probability = 0.5 if preset == "A2_noise" else 0.0
        image, effects = scan_noise(image, rng, jpeg_probability=probability)
        actions.extend({"operation": "scan", **effect} for effect in effects)
    if compress:
        image, params = jpeg(image, rng)
        actions.append({"operation": "scan", "effect": "jpeg", **params})
    height, width = image.shape[:2]
    return StructureSample(image, objects, words, (width, height)), meta


def augmentation_seed(sample_id: str, preset: str, replica: int, base_seed: int) -> int:
    parameters = json.dumps(
        [sample_id, preset, replica, base_seed], separators=(",", ":")
    ).encode()
    return int.from_bytes(hashlib.sha256(parameters).digest()[:8], "big")


def _choose_transforms(preset: Preset, rng: Generator) -> tuple[bool, bool, bool, bool]:
    if preset != "A4_combined":
        return preset == "A1_lines", preset == "A3_skew", preset == "A2_noise", False
    while True:
        lines, skew, noise, compress = (
            bool(value) for value in rng.random(4) < [0.5, 0.3, 0.6, 0.5]
        )
        if lines or skew or noise or compress:
            return lines, skew, noise, compress
