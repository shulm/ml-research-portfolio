import numpy as np
import pytest

from ml_portfolio.probabilistic_calibration import (
    compare_singleton_vs_confidence,
    fair_crps,
    finite_ensemble_coverage,
    weighted_interval_score,
)


def test_fair_crps_matches_bruteforce():
    rng = np.random.default_rng(11)
    ens = rng.normal(0.0, 1.0, size=(20, 16))
    y = rng.normal(0.0, 1.0, size=20)
    fast = fair_crps(ens, y)

    # Brute-force check
    m = ens.shape[1]
    bf = np.empty(20)
    for row in range(20):
        t1 = np.mean(np.abs(ens[row] - y[row]))
        diffs = [abs(ens[row, i] - ens[row, j]) for i in range(m) for j in range(m) if i != j]
        t2 = sum(diffs) / (2.0 * m * (m - 1))
        bf[row] = t1 - t2
    np.testing.assert_allclose(fast, bf, rtol=1e-12, atol=1e-12)


def test_weighted_interval_score_exact_median_and_bounds():
    y = np.array([10.0, 20.0])
    med = np.array([10.0, 15.0])
    intervals = {
        0.5: (np.array([8.0, 12.0]), np.array([12.0, 18.0])),
        0.1: (np.array([5.0, 10.0]), np.array([15.0, 22.0])),
    }
    wis = weighted_interval_score(y, med, intervals)
    # Obs 0: inside both intervals; median exact -> (0 + 0.25*4 + 0.05*10)/2.5 = 1.5/2.5 = 0.6
    assert wis[0] == pytest.approx(0.6)
    assert wis[1] > wis[0]


def test_finite_ensemble_coverage_exchangeable_reference():
    rng = np.random.default_rng(99)
    ens = rng.normal(0.0, 1.0, size=(4000, 32))
    y = rng.normal(0.0, 1.0, size=4000)
    res = finite_ensemble_coverage(ens, y, order_low=1, order_high=-2)
    assert res["exchangeable_reference"] == pytest.approx(29.0 / 33.0)
    assert res["empirical_coverage"] == pytest.approx(29.0 / 33.0, abs=0.02)

    # Underdispersed ensemble has negative coverage gap
    under = finite_ensemble_coverage(0.5 * ens, y, order_low=1, order_high=-2)
    assert under["coverage_gap"] < -0.15


def test_singleton_vs_confidence_matched_counts():
    rng = np.random.default_rng(5)
    n = 300
    probs = rng.dirichlet([2.0, 1.0, 1.0], size=n)
    y_true = np.zeros(n, dtype=int)
    is_known = np.arange(n) < 220
    out = compare_singleton_vs_confidence(probs, y_true, is_known, q_hat=0.55)
    assert np.all(out["conf_known_correct_rate"] >= out["comp_known_correct_rate"] - 1e-9)
