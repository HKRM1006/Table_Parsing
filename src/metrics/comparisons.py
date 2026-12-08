"""Paired page/table contrasts with fixed preregistered family sizes."""

from dataclasses import dataclass

import numpy as np

from .stats import cluster_weights, holm


@dataclass(frozen=True)
class Contrast:
    baseline: dict[str, float]
    variant: dict[str, float]
    constraints_ok: bool
    mechanism_supported: bool
    seed_deltas: tuple[float, ...] = ()


@dataclass(frozen=True)
class StressContrast:
    baseline: dict[str, dict[str, float]]
    variant: dict[str, dict[str, float]]
    constraints_ok: bool
    mechanism_supported: bool
    seed_deltas: tuple[float, ...] = ()


def stress_bootstrap(
    contrast: StressContrast, spec: dict
) -> tuple[float, np.ndarray, int]:
    primary = spec["tsr"]["primary"]
    excluded = {"orig", *primary["exclude"]}
    conditions = [name for name in spec["tsr"]["S2_tests"] if name not in excluded]
    differences: dict[str, dict[str, float]] = {}
    for name in conditions:
        before, after = contrast.baseline[name], contrast.variant[name]
        if not before or before.keys() != after.keys():
            raise ValueError(f"Paired stress IDs must match for {name}")
        differences[name] = {
            item: 100 * (after[item] - before[item]) for item in before
        }
    ids = sorted({item for condition in differences.values() for item in condition})
    values = np.zeros((len(ids), len(conditions)))
    included = np.zeros((len(ids), len(conditions)), dtype=bool)
    for index, item in enumerate(ids):
        for column, name in enumerate(conditions):
            if item in differences[name]:
                values[index, column] = differences[name][item]
                included[index, column] = True
    if not np.isfinite(values).all():
        raise ValueError("Invalid stress observation")
    counts = included.sum(axis=0)
    delta = float((values.sum(axis=0) / counts).mean())
    weights = cluster_weights(ids, spec["stats"]["bootstrap_n"], spec["tuning"]["seed"])
    sampled_counts = weights @ included
    if np.any(sampled_counts == 0):
        raise ValueError("A stress subset has no observations in a bootstrap draw")
    draws = ((weights @ values) / sampled_counts).mean(axis=1)
    return delta, draws, len(ids)


def family_results(
    comparisons: dict[str, Contrast | StressContrast], family: str, spec: dict
) -> dict:
    stats = spec["stats"]
    names = stats["families"][family]
    threshold = spec["sesoi"][
        "td_pass_points" if family == "td" else "tsr_stress_macro_points"
    ]
    alpha = 1 - stats["ci"]
    results = {}
    for name, contrast in comparisons.items():
        if not np.isfinite(contrast.seed_deltas).all():
            raise ValueError("Invalid seed observation")
        if isinstance(contrast, StressContrast):
            if family != "tsr":
                raise ValueError("Stress contrasts require the TSR family")
            delta, draws, count = stress_bootstrap(contrast, spec)
        else:
            delta, draws, count = _bootstrap(contrast, spec)
        tail = min(np.count_nonzero(draws <= 0), np.count_nonzero(draws >= 0))
        p = min(1.0, 2 * (1 + tail) / (len(draws) + 1))
        simultaneous = alpha / (2 * len(names))
        results[name] = {
            "delta_points": delta,
            "ci95": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
            "ci_family": np.quantile(draws, [simultaneous, 1 - simultaneous]).tolist(),
            "p": float(p),
            "n": count,
            "bootstrap_n": len(draws),
            "sesoi_points": threshold,
            "seed_count": max(1, len(contrast.seed_deltas)),
            "mechanism_supported": contrast.mechanism_supported,
            "constraints_ok": contrast.constraints_ok,
        }
    corrected = holm({name: row["p"] for name, row in results.items()}, names)
    for name, row in results.items():
        contrast = comparisons[name]
        low, high = row["ci_family"]
        row["p_holm"] = corrected[name]
        significant = corrected[name] <= alpha
        if not contrast.constraints_ok:
            level = "NEGATIVE"
        elif len(set(np.sign(contrast.seed_deltas))) > 1:
            level = "INCONCLUSIVE"
        elif high < 0 and significant:
            level = "NEGATIVE"
        elif row["delta_points"] + 1e-12 < threshold:
            level = "INCONCLUSIVE"
        elif low > 0 and significant and contrast.mechanism_supported:
            level = "CONFIRMED"
        else:
            level = "SUGGESTIVE"
        row["level"] = level
    return results


def _bootstrap(contrast: Contrast, spec: dict) -> tuple[float, np.ndarray, int]:
    if not contrast.baseline or contrast.baseline.keys() != contrast.variant.keys():
        raise ValueError("Paired IDs must match")
    differences = np.array(
        [
            100 * (contrast.variant[k] - contrast.baseline[k])
            for k in sorted(contrast.baseline)
        ]
    )
    if not np.isfinite(differences).all():
        raise ValueError("Invalid observation")
    rng = np.random.default_rng(spec["tuning"]["seed"])
    draws = np.array(
        [
            rng.choice(differences, size=len(differences)).mean()
            for _ in range(spec["stats"]["bootstrap_n"])
        ]
    )
    return float(differences.mean()), draws, len(differences)
