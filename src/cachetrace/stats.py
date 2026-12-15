"""Cluster bootstrap for ratio-of-sums statistics.

The unit of resampling is a cluster (a trajectory, or a task for paired contrasts). Every column
holds one value per cluster; a resample draws clusters with replacement and sums each column.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

SEED = 20261214
N_BOOT = 2000
MIN_N_FOR_CI = 30


def cluster_bootstrap(
    cols: Sequence[np.ndarray],
    stat: Callable[..., np.ndarray],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> np.ndarray:
    """Values of ``stat(*column_sums)`` over ``n_boot`` cluster resamples.

    ``stat`` receives one array of resampled sums per column (each of length ``n_boot``) and
    returns one or more statistics with resamples along the last axis.
    """
    arrs = [np.asarray(c, dtype=np.float64) for c in cols]
    n = len(arrs[0])
    if n == 0 or any(len(a) != n for a in arrs):
        raise ValueError("columns must be non-empty and of equal length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    sums = [a[idx].sum(axis=1) for a in arrs]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(stat(*sums), dtype=np.float64)


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [a, 1.0 - a])
    return float(lo), float(hi)


def ratio(num: float, den: float) -> float | None:
    return float(num) / float(den) if den else None


def ratio_of_sums_ci(
    num: Sequence[float], den: Sequence[float], *, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile CI of sum(num) / sum(den), resampling clusters."""
    vals = cluster_bootstrap(
        [np.asarray(num), np.asarray(den)], np.divide, n_boot=n_boot, seed=seed
    )
    return percentile_ci(vals)


def ratio_difference_ci(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% CI of sum(num_a)/sum(den_a) - sum(num_b)/sum(den_b), resampling paired clusters."""
    vals = cluster_bootstrap(
        [np.asarray(num_a), np.asarray(den_a), np.asarray(num_b), np.asarray(den_b)],
        lambda na, da, nb, db: na / da - nb / db,
        n_boot=n_boot,
        seed=seed,
    )
    return percentile_ci(vals)


def reuse_stats(cached: Sequence[int], prompt: Sequence[int]) -> dict:
    """R is token-weighted. U is the total prefill for this many trajectories.

    Each row holds the sums over one complete trajectory, including its first call.
    Both intervals use the same draws and are withheld for small cells.
    """
    hits = np.asarray(cached, dtype=np.int64)
    total = np.asarray(prompt, dtype=np.int64)
    if hits.shape != total.shape or hits.ndim != 1 or not len(hits):
        raise ValueError("expected paired trajectory totals")
    if (hits < 0).any() or (hits > total).any() or (total <= 0).any():
        raise ValueError("invalid cached or prompt token counts")
    result = {
        "R": float(hits.sum() / total.sum()),
        "U": int(total.sum() - hits.sum()),
        "R_ci95": None,
        "U_ci95": None,
    }
    if len(hits) >= MIN_N_FOR_CI:
        k, n = cluster_bootstrap([hits, total], lambda h, t: np.stack((h, t)))
        result["R_ci95"] = percentile_ci(k / n)
        result["U_ci95"] = percentile_ci(n - k)
    return result
