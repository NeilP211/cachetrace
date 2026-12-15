"""Trajectory-level bootstrap tests, including a known population ratio."""

import numpy as np

from cachetrace.stats import ratio_difference_ci, ratio_of_sums_ci, reuse_stats


def test_ratio_of_sums_coverage():
    # E[cached | prompt] = 0.4 * prompt, so E[cached] / E[prompt] = 0.4.
    rng = np.random.default_rng(20261214)
    covered = 0
    for _ in range(300):
        prompt = rng.integers(20, 101, size=160)
        cached = rng.binomial(prompt, 0.4)
        lo, hi = ratio_of_sums_ci(cached, prompt)
        covered += lo <= 0.4 <= hi
    print(f"95% ratio CI coverage: {covered}/300")
    assert covered >= 279


def test_reuse_is_token_weighted_and_small_cells_have_no_ci():
    assert reuse_stats([0, 8], [1, 9]) == {"R": 0.8, "U": 2, "R_ci95": None, "U_ci95": None}
    assert reuse_stats([1] * 29, [2] * 29)["R_ci95"] is None


def test_both_intervals_resample_the_same_whole_trajectories():
    prompt = np.arange(1, 31)
    cached = prompt // 2
    s = reuse_stats(cached, prompt)
    draws = np.random.default_rng(20261214).integers(0, 30, (2000, 30))
    n = prompt[draws].sum(axis=1)
    k = cached[draws].sum(axis=1)
    assert s["U"] == sum(prompt - cached)
    assert np.allclose(s["U_ci95"], np.quantile(n - k, [0.025, 0.975]))
    assert np.allclose(s["R_ci95"], np.quantile(k / n, [0.025, 0.975]))
    assert ratio_difference_ci(cached, prompt, cached, prompt) == (0.0, 0.0)
