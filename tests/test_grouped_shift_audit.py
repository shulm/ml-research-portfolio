import numpy as np
import pytest

from ml_portfolio.grouped_shift_audit import (
    equal_group_mse,
    equal_group_rmse,
    paired_group_comparison,
    pooled_mse,
    run_three_arm_grouped_cv,
)


def test_equal_group_vs_pooled_mse():
    # Group 0 has 100 samples with error 0.0; Group 1 has 10 samples with error 4.0
    y_true = np.zeros(110)
    y_pred = np.concatenate([np.zeros(100), np.full(10, 2.0)])
    groups = np.concatenate([np.zeros(100, dtype=int), np.ones(10, dtype=int)])

    assert pooled_mse(y_true, y_pred) == pytest.approx(40.0 / 110.0)
    assert equal_group_mse(y_true, y_pred, groups) == pytest.approx(2.0)
    assert equal_group_rmse(y_true, y_pred, groups) == pytest.approx(np.sqrt(2.0))


def test_three_arm_cv_exposes_metadata_vs_sensor_and_leakage():
    rng = np.random.default_rng(123)
    n_groups = 10
    n_per_group = 30
    groups = np.repeat(np.arange(n_groups), n_per_group)
    n = n_groups * n_per_group

    # Metadata encodes group-level baseline; sensor carries genuine within-group signal + group nuisance
    group_offset = rng.normal(0.0, 2.5, size=n_groups)
    meta_feat = group_offset[groups][:, None] + rng.normal(0.0, 0.1, size=(n, 1))
    true_signal = rng.normal(0.0, 1.5, size=n)
    nuisance = rng.normal(0.0, 1.0, size=(n_groups, 12))[groups] + rng.normal(0.0, 0.05, size=(n, 12))
    X_sensor = np.hstack([true_signal[:, None] + rng.normal(0.0, 0.25, size=(n, 1)), nuisance])
    y = 1.5 * meta_feat[:, 0] + 1.2 * true_signal + rng.normal(0.0, 0.2, size=n)

    res = run_three_arm_grouped_cv(X_sensor, meta_feat, y, groups, seed=42)
    # Combined M+X beats metadata-only M under grouped CV
    assert res["grouped"]["M+X"]["rmse_eq"] < res["grouped"]["M"]["rmse_eq"]
    assert res["contrast_mx_vs_m_grouped"]["win_fraction"] >= 0.8
    # Naive random split over-optimistically reduces sensor-only error due to group nuisance memorization
    assert res["naive"]["X"]["rmse_eq"] < res["grouped"]["X"]["rmse_eq"]


def test_paired_group_comparison_fields():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pa = np.array([1.1, 1.9, 3.1, 3.9])
    pb = np.array([1.5, 2.5, 3.5, 4.5])
    g = np.array([0, 0, 1, 1])
    out = paired_group_comparison(y, pa, pb, g)
    assert out["delta_mse_eq"] > 0.0
    assert out["win_fraction"] == 1.0
    assert 0.0 < out["rel_rmse_eq_reduction"] < 1.0
