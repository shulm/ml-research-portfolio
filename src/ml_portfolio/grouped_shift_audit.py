"""Three-arm evaluation protocol and leakage audit under grouped shift.

Implements equal-group mean squared error, paired group-level comparisons,
and strict group-disjoint vs. naive random-split evaluation from:
    D. Shulman, "Does the sensor beat the metadata? Evaluating sensor
    prediction under grouped deployment shift" (JABE-D-26-00392).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def pooled_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute sample-weighted pooled MSE."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_t - y_p) ** 2))


def equal_group_mse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Compute equal-group MSE = (1/K) * sum_g MSE_g."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    g_arr = np.asarray(groups)
    uniq = np.unique(g_arr)
    if uniq.size == 0:
        raise ValueError("groups must be non-empty.")
    group_errors = [float(np.mean((y_t[g_arr == g] - y_p[g_arr == g]) ** 2)) for g in uniq]
    return float(np.mean(group_errors))


def equal_group_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Compute sqrt(equal_group_mse)."""
    return float(np.sqrt(equal_group_mse(y_true, y_pred, groups)))


def paired_group_comparison(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_baseline: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Compare candidate arm against baseline arm at the deployment-group level.

    Positive delta_mse_eq and positive rel_rmse_eq_reduction indicate that
    pred_candidate improves over pred_baseline.
    """
    y_t = np.asarray(y_true, dtype=float)
    p_a = np.asarray(pred_candidate, dtype=float)
    p_b = np.asarray(pred_baseline, dtype=float)
    g_arr = np.asarray(groups)
    uniq = np.unique(g_arr)

    mse_a: dict[Any, float] = {}
    mse_b: dict[Any, float] = {}
    rmse_a: dict[Any, float] = {}
    rmse_b: dict[Any, float] = {}
    for g in uniq:
        mask = g_arr == g
        ea = float(np.mean((y_t[mask] - p_a[mask]) ** 2))
        eb = float(np.mean((y_t[mask] - p_b[mask]) ** 2))
        mse_a[g] = ea
        mse_b[g] = eb
        rmse_a[g] = float(np.sqrt(ea))
        rmse_b[g] = float(np.sqrt(eb))

    ea_vals = np.array(list(mse_a.values()))
    eb_vals = np.array(list(mse_b.values()))
    eq_mse_a = float(np.mean(ea_vals))
    eq_mse_b = float(np.mean(eb_vals))
    eq_rmse_a = float(np.sqrt(eq_mse_a))
    eq_rmse_b = float(np.sqrt(eq_mse_b))

    rel_reduction = float(1.0 - eq_rmse_a / eq_rmse_b) if eq_rmse_b > 0.0 else 0.0
    win_fraction = float(np.mean(ea_vals < eb_vals))

    return {
        "mse_eq_candidate": eq_mse_a,
        "mse_eq_baseline": eq_mse_b,
        "rmse_eq_candidate": eq_rmse_a,
        "rmse_eq_baseline": eq_rmse_b,
        "delta_mse_eq": eq_mse_b - eq_mse_a,
        "rel_rmse_eq_reduction": rel_reduction,
        "win_fraction": win_fraction,
        "p90_group_rmse_candidate": float(np.percentile(list(rmse_a.values()), 90)),
        "p90_group_rmse_baseline": float(np.percentile(list(rmse_b.values()), 90)),
        "group_rmse_candidate": rmse_a,
        "group_rmse_baseline": rmse_b,
    }


def _default_ridge_factory() -> Any:
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))


def _oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_factory: Callable[[], Any],
) -> np.ndarray:
    oof = np.empty_like(y, dtype=float)
    for train_idx, test_idx in splits:
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict(X[test_idx])
    return oof


def run_three_arm_grouped_cv(
    X_sensor: np.ndarray,
    X_meta: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_factory: Callable[[], Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run matched three-arm (M, X, M+X) evaluation under grouped and naive CV.

    Uses LeaveOneGroupOut for the honest grouped split and KFold(shuffle=True)
    with matching fold count as the naive random-split comparator.
    """
    Xs = np.asarray(X_sensor, dtype=float)
    Xm = np.asarray(X_meta, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    g_arr = np.asarray(groups)
    if Xs.shape[0] != Xm.shape[0] or Xs.shape[0] != y_arr.shape[0] or Xs.shape[0] != g_arr.shape[0]:
        raise ValueError("All inputs must share the same number of samples.")

    factory = model_factory or _default_ridge_factory
    X_combined = np.hstack([Xm, Xs])

    logo = LeaveOneGroupOut()
    grouped_splits = list(logo.split(X_combined, y_arr, g_arr))
    n_groups = len(grouped_splits)
    if n_groups < 2:
        raise ValueError("At least 2 distinct groups are required.")

    naive_kf = KFold(n_splits=n_groups, shuffle=True, random_state=seed)
    naive_splits = list(naive_kf.split(X_combined, y_arr))

    preds_grouped = {
        "M": _oof_predictions(Xm, y_arr, grouped_splits, factory),
        "X": _oof_predictions(Xs, y_arr, grouped_splits, factory),
        "M+X": _oof_predictions(X_combined, y_arr, grouped_splits, factory),
    }
    preds_naive = {
        "M": _oof_predictions(Xm, y_arr, naive_splits, factory),
        "X": _oof_predictions(Xs, y_arr, naive_splits, factory),
        "M+X": _oof_predictions(X_combined, y_arr, naive_splits, factory),
    }

    return {
        "grouped": {
            arm: {
                "rmse_eq": equal_group_rmse(y_arr, p, g_arr),
                "rmse_pool": float(np.sqrt(pooled_mse(y_arr, p))),
            }
            for arm, p in preds_grouped.items()
        },
        "naive": {
            arm: {
                "rmse_eq": equal_group_rmse(y_arr, p, g_arr),
                "rmse_pool": float(np.sqrt(pooled_mse(y_arr, p))),
            }
            for arm, p in preds_naive.items()
        },
        "contrast_mx_vs_m_grouped": paired_group_comparison(
            y_arr, preds_grouped["M+X"], preds_grouped["M"], g_arr
        ),
        "contrast_x_vs_m_grouped": paired_group_comparison(
            y_arr, preds_grouped["X"], preds_grouped["M"], g_arr
        ),
        "preds_grouped": preds_grouped,
        "preds_naive": preds_naive,
    }
