"""Statistics for honest comparisons.

Two decoders (or two models) evaluated on the same held-out shots should be compared
with a paired test, not by eyeballing two error rates.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(a_wrong: np.ndarray, b_wrong: np.ndarray) -> dict:
    """Exact McNemar test on paired outcomes.

    a_wrong, b_wrong: boolean arrays over the same shots. Returns the discordant
    counts and the two-sided exact p-value for "A and B have the same error rate".
    """
    a_wrong = np.asarray(a_wrong, dtype=bool)
    b_wrong = np.asarray(b_wrong, dtype=bool)
    if a_wrong.shape != b_wrong.shape:
        raise ValueError("paired arrays must have the same shape")
    only_a = int(np.sum(a_wrong & ~b_wrong))
    only_b = int(np.sum(~a_wrong & b_wrong))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"only_a_wrong": only_a, "only_b_wrong": only_b, "p_value": p,
            "a_rate": float(a_wrong.mean()), "b_rate": float(b_wrong.mean())}


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def per_round_error(shot_error: float, rounds: int) -> float:
    """Convert a per-shot logical error rate into a per-round rate.

    Uses the standard relation 1 - 2*E = (1 - 2*e)^rounds, valid below 50 percent.
    """
    if not 0 <= shot_error < 0.5:
        raise ValueError("shot error must be in [0, 0.5)")
    return 0.5 * (1 - (1 - 2 * shot_error) ** (1 / rounds))


def permuted_labels(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Shuffle labels to build a null control: a model trained on these should score at chance."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.asarray(labels))
