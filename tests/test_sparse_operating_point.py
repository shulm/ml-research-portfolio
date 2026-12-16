import numpy as np
import pytest

from ml_portfolio.sparse_operating_point import (
    exponential_labeling_prob,
    horvitz_thompson_jaccard,
    mcar_corrected_jaccard,
    naive_jaccard,
    simulate_operating_point_audit,
)


def test_mcar_correction_recovers_dense_jaccard():
    # Under exact MCAR thinning at rate s: TP = s*A, FP = B + (1-s)*A, FN = s*C
    a, b, c = 80.0, 20.0, 25.0
    s = 0.25
    tp = s * a
    fp = b + (1.0 - s) * a
    fn = s * c
    dense = naive_jaccard(a, b, c)
    assert mcar_corrected_jaccard(tp, fp, fn, s) == pytest.approx(dense, rel=1e-12)
    assert naive_jaccard(tp, fp, fn) < dense


def test_horvitz_thompson_reduces_to_mcar_when_uniform():
    rng = np.random.default_rng(7)
    s = 0.3
    a, b, c = 60, 15, 20
    tp_probs = np.full(int(round(s * a)), s)
    fn_probs = np.full(int(round(s * c)), s)
    ht = horvitz_thompson_jaccard(tp_probs, fn_probs, n_pred=a + b)
    mcar = mcar_corrected_jaccard(s * a, b + (1.0 - s) * a, s * c, s)
    assert ht == pytest.approx(mcar, rel=1e-12)
    assert rng.random() >= 0.0


def test_exponential_labeling_prob_hits_target_rate():
    u = np.linspace(0.0, 1.0, 500)
    for gamma in (0.0, -2.5, 2.5):
        pi = exponential_labeling_prob(u, gamma=gamma, target_rate=0.2)
        assert np.all((pi > 0.0) & (pi <= 1.0))
        assert float(np.mean(pi)) == pytest.approx(0.2, abs=1e-5)


def test_simulation_audit_reduces_displacement():
    recs = simulate_operating_point_audit(seed=42, n_objects=2500, sparsity_rates=(1.0, 0.2, 0.05), gammas=(0.0, 2.5))
    mcar_005 = [r for r in recs if r["gamma"] == 0.0 and r["target_s"] == 0.05][0]
    assert abs(mcar_005["mcar_shift"]) < abs(mcar_005["naive_shift"])
    mnar_005 = [r for r in recs if r["gamma"] == 2.5 and r["target_s"] == 0.05][0]
    assert abs(mnar_005["ht_shift"]) <= abs(mnar_005["mcar_shift"]) + 2.0
