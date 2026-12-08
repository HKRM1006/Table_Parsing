"""Paired page-level oracle attribution for TD, TSR, and OCR (Shapley)."""

from itertools import combinations, product
from math import factorial
from typing import Any

import numpy as np

from .stats import bootstrap_ci

STAGES = ("TD", "TSR", "OCR")
COMBINATIONS = tuple("".join(bits) for bits in product("GP", repeat=len(STAGES)))


def combination(stages: set[str]) -> str:
    return "".join("P" if stage in stages else "G" for stage in STAGES)


def shapley(teds_values: dict[str, float]) -> dict[str, float]:
    if set(teds_values) != set(COMBINATIONS):
        raise ValueError("Shapley requires all eight oracle combinations")
    result = {}
    for stage in STAGES:
        other = tuple(item for item in STAGES if item != stage)
        value = 0.0
        for size in range(len(other) + 1):
            coefficient = (
                factorial(size) * factorial(len(other) - size) / factorial(len(STAGES))
            )
            for subset in combinations(other, size):
                left = combination(set(subset))
                right = combination(set(subset) | {stage})
                value += coefficient * (teds_values[left] - teds_values[right])
        result[stage] = value
    return result


def attribute(
    scores: list[dict[str, float]], *, n_bootstrap: int = 1000, seed: int = 42
) -> dict[str, Any]:
    if not scores:
        raise ValueError("Attribution requires at least one valid page")
    per_page = [shapley(row) for row in scores]
    means = {key: float(np.mean([row[key] for row in scores])) for key in COMBINATIONS}
    phi = shapley(means)
    total_loss = means["GGG"] - means["PPP"]
    residual = sum(phi.values()) - total_loss
    intervals = {
        stage: bootstrap_ci([page[stage] for page in per_page], n_bootstrap, seed)
        for stage in STAGES
    }
    ranking = sorted(STAGES, key=lambda stage: -phi[stage])
    first, second = ranking[:2]
    first_ci, second_ci = intervals[first], intervals[second]
    overlaps = max(first_ci[0], second_ci[0]) <= min(first_ci[1], second_ci[1])
    passes = means["GGG"] >= 0.999 and abs(residual) <= 1e-6
    return {
        "n": len(scores),
        "combinations": means,
        "total_loss": total_loss,
        "shapley": phi,
        "share": {
            stage: phi[stage] / total_loss if total_loss else None for stage in STAGES
        },
        "ci95": intervals,
        "gain_fix": {
            stage: means[combination(set(STAGES) - {stage})] - means["PPP"]
            for stage in STAGES
        },
        "loss_only": {
            stage: means["GGG"] - means[combination({stage})] for stage in STAGES
        },
        "negative_stages": [stage for stage in STAGES if phi[stage] < 0],
        "priority_stage": first if passes else None,
        "priority_confidence": ("low" if overlaps else "high") if passes else None,
        "priority_candidates": (
            ([first, second] if overlaps else [first]) if passes else []
        ),
        "sanity": {
            "ggg": means["GGG"],
            "efficiency_residual": residual,
            "pass": passes,
        },
    }
