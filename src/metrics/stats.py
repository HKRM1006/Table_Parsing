"""Bootstrap confidence intervals, paired bootstrap, cluster weights, and Holm correction."""

from collections.abc import Sequence

import numpy as np


def holm(p_values: dict[str, float], family: Sequence[str]) -> dict[str, float]:
    """Keep unobserved preregistered comparisons in the family size."""
    if len(set(family)) != len(family) or not p_values.keys() <= set(family):
        raise ValueError("Invalid comparison family")
    if any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("Invalid p-value")
    adjusted = {}
    previous = 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.__getitem__)):
        previous = min(1.0, max(previous, (len(family) - rank) * p_values[name]))
        adjusted[name] = previous
    return adjusted


def bootstrap_ci(
    values: Sequence[float], n: int = 1000, seed: int = 42
) -> tuple[float, float]:
    samples = np.asarray(values, dtype=float)
    if samples.size == 0 or n < 1:
        raise ValueError("Bootstrap requires observations and at least one resample")
    generator = np.random.default_rng(seed)
    means = [generator.choice(samples, size=samples.size).mean() for _ in range(n)]
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 1000, seed: int = 42
) -> tuple[float, float]:
    return bootstrap_ci(
        [left - right for left, right in zip(a, b, strict=True)], n, seed
    )


def cluster_weights(table_ids: Sequence[str], repeats: int, seed: int) -> np.ndarray:
    """Columns follow sorted unique table IDs. A draw weights all crops of that table."""
    count = len(set(table_ids))
    if count == 0:
        return np.zeros((repeats, 0))
    rng = np.random.default_rng(seed)
    return rng.multinomial(count, np.full(count, 1.0 / count), size=repeats).astype(
        float
    )
