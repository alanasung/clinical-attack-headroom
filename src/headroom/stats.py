"""Small statistics helpers."""

from __future__ import annotations

import numpy as np
from scipy import stats


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap_diff(a: list[np.ndarray], b: list[np.ndarray], n_boot: int = 2000, seed: int = 0):
    """CI for mean(a) - mean(b) resampling seeds (clusters) and prompts within seed."""
    rng = np.random.default_rng(seed)
    S = len(a)
    diffs = []
    for _ in range(n_boot):
        ss = rng.integers(0, S, size=S)
        ma = np.concatenate([rng.choice(a[s], size=len(a[s])) for s in ss]).mean()
        mb = np.concatenate([rng.choice(b[s], size=len(b[s])) for s in ss]).mean()
        diffs.append(ma - mb)
    d = np.concatenate(a).mean() - np.concatenate(b).mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(d), float(lo), float(hi)
