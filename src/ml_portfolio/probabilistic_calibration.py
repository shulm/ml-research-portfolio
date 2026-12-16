"""Probabilistic uncertainty quantification, scoring, and selective gating.

Implements:
- Unbiased finite-ensemble fair CRPS and order-statistic interval coverage
  (SN Computer Science submission SNCS-D-26-10977).
- Weighted Interval Score (WIS) for quantile forecasts (CDC FluSight / CU-ARNB_Net).
- Matched-calibration singleton-set vs. confidence-only gating for open-set
  rejection (SIVP R1 submission fcd80db1).
"""

from __future__ import annotations

import numpy as np


def fair_crps(ensemble: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute unbiased finite-ensemble fair CRPS per observation.

    Parameters
    ----------
    ensemble : array-like of shape (n_obs, M) or (M,)
        M >= 2 ensemble members per observation.
    y_true : array-like of shape (n_obs,) or scalar
        Realized scalar targets.
    """
    ens = np.asarray(ensemble, dtype=float)
    single = ens.ndim == 1
    if single:
        ens = ens[None, :]
    y = np.atleast_1d(np.asarray(y_true, dtype=float))
    m = ens.shape[1]
    if m < 2:
        raise ValueError(f"fair_crps requires M >= 2 ensemble members, got {m}.")
    if ens.shape[0] != y.shape[0]:
        raise ValueError("ensemble and y_true must have matching observation counts.")

    term_obs = np.mean(np.abs(ens - y[:, None]), axis=1)
    # Sum of |x_i - x_j| over all i != j divided by 2*M*(M-1)
    sorted_ens = np.sort(ens, axis=1)
    idx = np.arange(m, dtype=float)
    # 2 * sum_{i<j} (x_{(j)} - x_{(i)}) = 2 * sum_k (2*k - M + 1) * x_{(k)}
    weights = (2.0 * idx - m + 1.0)[None, :]
    pairwise_sum_all = 2.0 * np.sum(weights * sorted_ens, axis=1)
    term_spread = pairwise_sum_all / (2.0 * m * (m - 1))
    scores = term_obs - term_spread
    return scores[0] if single else scores


def weighted_interval_score(
    y_true: np.ndarray,
    median: np.ndarray,
    intervals: dict[float, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute Bracher et al. Weighted Interval Score (WIS).

    Parameters
    ----------
    y_true : array-like of shape (n_obs,)
    median : array-like of shape (n_obs,)
    intervals : dict mapping alpha in (0, 1) -> (lower, upper) arrays
        Each key alpha corresponds to the central (1 - alpha) prediction interval.
    """
    y = np.asarray(y_true, dtype=float)
    m = np.asarray(median, dtype=float)
    k = len(intervals)
    if k == 0:
        raise ValueError("intervals must contain at least one alpha level.")

    total = 0.5 * np.abs(y - m)
    for alpha, (lo, hi) in intervals.items():
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        lo_a = np.asarray(lo, dtype=float)
        hi_a = np.asarray(hi, dtype=float)
        if np.any(lo_a > hi_a):
            raise ValueError(f"Lower bound exceeds upper bound for alpha={alpha}.")
        width = hi_a - lo_a
        under = (2.0 / alpha) * np.maximum(0.0, lo_a - y)
        over = (2.0 / alpha) * np.maximum(0.0, y - hi_a)
        total = total + (alpha / 2.0) * (width + under + over)

    return total / (k + 0.5)


def finite_ensemble_coverage(
    ensemble: np.ndarray,
    y_true: np.ndarray,
    order_low: int = 1,
    order_high: int = -2,
) -> dict[str, float]:
    """Compute empirical coverage of [X_{(order_low)}, X_{(order_high)}] interval.

    For 0-based sorted indices order_low=1 (2nd order statistic) and
    order_high=-2 (second-to-last, e.g., 31st of 32), the continuous
    exchangeable reference coverage is (M - 2*trim - 1) / (M + 1), i.e., 29/33
    for M=32.
    """
    ens = np.asarray(ensemble, dtype=float)
    y = np.asarray(y_true, dtype=float)
    m = ens.shape[1]
    pos_low = order_low if order_low >= 0 else m + order_low
    pos_high = order_high if order_high >= 0 else m + order_high
    if not (0 <= pos_low < pos_high < m):
        raise ValueError(f"Invalid order indices ({order_low}, {order_high}) for M={m}.")

    sorted_ens = np.sort(ens, axis=1)
    lo = sorted_ens[:, pos_low]
    hi = sorted_ens[:, pos_high]
    covered = (y >= lo) & (y <= hi)
    ref_coverage = (pos_high - pos_low) / float(m + 1)

    return {
        "empirical_coverage": float(np.mean(covered)),
        "exchangeable_reference": float(ref_coverage),
        "coverage_gap": float(np.mean(covered) - ref_coverage),
        "mean_interval_width": float(np.mean(hi - lo)),
    }


def compare_singleton_vs_confidence(
    probs: np.ndarray,
    y_true: np.ndarray,
    is_known: np.ndarray,
    q_hat: float,
    tau_grid: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Compare composite singleton-set + confidence gating vs. confidence-only.

    For each threshold tau in tau_grid:
      - Composite rule accepts iff max(p) >= tau AND |{c : 1 - p_c <= q_hat}| == 1.
      - Confidence-only rule finds the threshold tau_conf matching the composite
        accepted-correct count on known samples, then evaluates unknown
        acceptance rate and correct-known coverage at that matched count.
    """
    p_arr = np.asarray(probs, dtype=float)
    y_arr = np.asarray(y_true, dtype=int)
    known = np.asarray(is_known, dtype=bool)
    if p_arr.shape[0] != y_arr.shape[0] or p_arr.shape[0] != known.shape[0]:
        raise ValueError("probs, y_true, and is_known must have matching lengths.")

    max_p = np.max(p_arr, axis=1)
    pred_cls = np.argmax(p_arr, axis=1)
    set_sizes = np.sum((1.0 - p_arr) <= q_hat, axis=1)
    is_singleton = set_sizes == 1
    correct_known = known & (pred_cls == y_arr)
    unknown = ~known

    if tau_grid is None:
        tau_grid = np.linspace(0.3, 0.95, 27)

    comp_correct = []
    comp_unknown_acc = []
    conf_unknown_acc = []
    comp_known_cov = []
    conf_known_cov = []

    n_known = max(1, int(np.sum(known)))
    n_unknown = max(1, int(np.sum(unknown)))
    candidate_taus = np.unique(np.concatenate([max_p, [0.0, 1.01]]))

    for tau in tau_grid:
        acc_comp = (max_p >= tau) & is_singleton
        target_correct = int(np.sum(acc_comp & correct_known))

        # Find highest confidence-only threshold achieving >= target_correct
        best_tau_conf = 1.01
        for tc in candidate_taus[::-1]:
            if int(np.sum((max_p >= tc) & correct_known)) >= target_correct:
                best_tau_conf = float(tc)
                break
        acc_conf = max_p >= best_tau_conf

        comp_correct.append(target_correct)
        comp_known_cov.append(float(np.sum(acc_comp & correct_known)) / n_known)
        conf_known_cov.append(float(np.sum(acc_conf & correct_known)) / n_known)
        comp_unknown_acc.append(float(np.sum(acc_comp & unknown)) / n_unknown)
        conf_unknown_acc.append(float(np.sum(acc_conf & unknown)) / n_unknown)

    return {
        "tau_grid": np.asarray(tau_grid, dtype=float),
        "accepted_correct_count": np.asarray(comp_correct, dtype=int),
        "comp_known_correct_rate": np.asarray(comp_known_cov, dtype=float),
        "conf_known_correct_rate": np.asarray(conf_known_cov, dtype=float),
        "comp_unknown_accept_rate": np.asarray(comp_unknown_acc, dtype=float),
        "conf_unknown_accept_rate": np.asarray(conf_unknown_acc, dtype=float),
    }
