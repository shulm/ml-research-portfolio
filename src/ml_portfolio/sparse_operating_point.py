"""Operating-point selection under sparse and score-dependent annotation.

Implements the MCAR count-corrected Jaccard selector and the direction-aware
Horvitz-Thompson extension from:
    D. Shulman, "Operating-point selection under sparse annotation:
    correction, identifiability, and ranking stability" (SSRN 7291675).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import brentq


def naive_jaccard(tp: float, fp: float, fn: float) -> float:
    """Compute standard sparse Jaccard TP / (TP + FP + FN)."""
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0.0 else 0.0


def mcar_corrected_jaccard(tp: float, fp: float, fn: float, s: float) -> float:
    """Compute MCAR count-corrected Jaccard TP / [s * (TP + FP) + FN].

    Under independent object labeling at probability s in (0, 1], detections of
    unlabeled real objects appear as false positives in sparse labels. Weighting
    observed detections TP + FP by s recovers A / (A + B + C) in expectation.
    """
    if not (0.0 < s <= 1.0):
        raise ValueError(f"Labeling rate s must lie in (0, 1], got {s}.")
    denom = s * (tp + fp) + fn
    return float(tp / denom) if denom > 0.0 else 0.0


def horvitz_thompson_jaccard(
    tp_probs: np.ndarray,
    fn_probs: np.ndarray,
    n_pred: float,
) -> float:
    """Compute direction-aware Horvitz-Thompson Jaccard estimator.

    Parameters
    ----------
    tp_probs : array-like
        Labeling probabilities pi(u_i) in (0, 1] for labeled true positives.
    fn_probs : array-like
        Labeling probabilities pi(u_i) in (0, 1] for labeled false negatives.
    n_pred : float
        Total observed detector predictions A + B at the candidate threshold.
    """
    tp_arr = np.asarray(tp_probs, dtype=float)
    fn_arr = np.asarray(fn_probs, dtype=float)
    if np.any(tp_arr <= 0.0) or np.any(fn_arr <= 0.0):
        raise ValueError("All labeling probabilities must be strictly positive.")
    a_hat = float(np.sum(1.0 / tp_arr)) if tp_arr.size else 0.0
    c_hat = float(np.sum(1.0 / fn_arr)) if fn_arr.size else 0.0
    denom = float(n_pred) + c_hat
    return float(a_hat / denom) if denom > 0.0 else 0.0


def exponential_labeling_prob(
    u: np.ndarray,
    gamma: float,
    target_rate: float,
) -> np.ndarray:
    """Compute pi_gamma(u) = min(1, c_gamma * exp(-gamma * (u - 0.5))).

    Calibrates c_gamma via bisection so the mean labeling probability across u
    matches target_rate in (0, 1]. gamma = 0 yields uniform MCAR labeling,
    gamma > 0 over-samples low-scoring objects (reversed MNAR), and gamma < 0
    over-samples high-scoring objects (forward MNAR).
    """
    u_arr = np.asarray(u, dtype=float)
    if not (0.0 < target_rate <= 1.0):
        raise ValueError(f"target_rate must lie in (0, 1], got {target_rate}.")
    if target_rate == 1.0:
        return np.ones_like(u_arr, dtype=float)
    if abs(gamma) < 1e-12:
        return np.full_like(u_arr, float(target_rate), dtype=float)

    raw = np.exp(-gamma * (u_arr - 0.5))

    def residual(log_c: float) -> float:
        c = np.exp(log_c)
        return float(np.mean(np.minimum(1.0, c * raw)) - target_rate)

    lo, hi = -30.0, 30.0
    while residual(lo) > 0.0:
        lo -= 20.0
    while residual(hi) < 0.0:
        hi += 20.0
    log_c_star = float(brentq(residual, lo, hi, xtol=1e-10))
    return np.minimum(1.0, np.exp(log_c_star) * raw)


def _select_threshold_percentile(
    candidate_scores: np.ndarray,
    is_real: np.ndarray,
    labeled_mask: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    grid: np.ndarray,
) -> float:
    """Return the pooled candidate-score percentile maximizing score_fn."""
    best_p = float(grid[0])
    best_val = -np.inf
    for p in grid:
        tau = float(np.percentile(candidate_scores, p))
        pred = candidate_scores >= tau
        val = score_fn(pred, labeled_mask & is_real)
        if val > best_val:
            best_val = val
            best_p = float(p)
    return best_p


def simulate_operating_point_audit(
    seed: int = 42,
    n_objects: int = 4000,
    sparsity_rates: tuple[float, ...] = (1.0, 0.5, 0.2, 0.1, 0.05),
    gammas: tuple[float, ...] = (0.0, -2.5, 2.5),
) -> list[dict[str, float]]:
    """Run a controlled MCAR and score-dependent (MNAR) operating-point audit.

    Returns per-(gamma, sparsity_rate) percentile displacements relative to the
    complete-annotation oracle operating point for naive, MCAR-corrected, and
    Horvitz-Thompson (oracle-pi) selectors.
    """
    rng = np.random.default_rng(seed)
    # Candidate pool: one object candidate + one background candidate per object
    obj_scores = rng.beta(3.2, 1.8, size=n_objects)
    bg_scores = rng.beta(1.5, 4.0, size=n_objects)
    candidate_scores = np.concatenate([obj_scores, bg_scores])
    is_real = np.concatenate([np.ones(n_objects, dtype=bool), np.zeros(n_objects, dtype=bool)])

    # Score percentile u in [0, 1] for each real object among pooled candidates
    order_pos = np.searchsorted(np.sort(candidate_scores), obj_scores, side="right")
    obj_u = order_pos / float(candidate_scores.size)
    grid = np.linspace(5.0, 95.0, 91)

    def oracle_fn(pred: np.ndarray, real_mask: np.ndarray) -> float:
        tp = float(np.sum(pred & real_mask))
        fp = float(np.sum(pred & ~real_mask))
        fn = float(np.sum(~pred & real_mask))
        return naive_jaccard(tp, fp, fn)

    oracle_p = _select_threshold_percentile(
        candidate_scores, is_real, np.ones_like(is_real, dtype=bool), oracle_fn, grid
    )

    records: list[dict[str, float]] = []
    for gamma in gammas:
        for s in sparsity_rates:
            pi_obj = exponential_labeling_prob(obj_u, gamma=gamma, target_rate=s)
            labeled_obj = rng.random(n_objects) < pi_obj
            # Ensure at least one labeled object under extreme sparsity
            if not np.any(labeled_obj):
                labeled_obj[0] = True
            labeled_mask = np.concatenate([labeled_obj, np.zeros(n_objects, dtype=bool)])
            s_hat = float(np.mean(labeled_obj))

            def naive_fn(pred: np.ndarray, obs_mask: np.ndarray) -> float:
                tp = float(np.sum(pred & obs_mask))
                fp = float(np.sum(pred & ~obs_mask))
                fn = float(np.sum(~pred & obs_mask))
                return naive_jaccard(tp, fp, fn)

            def mcar_fn(pred: np.ndarray, obs_mask: np.ndarray) -> float:
                tp = float(np.sum(pred & obs_mask))
                fp = float(np.sum(pred & ~obs_mask))
                fn = float(np.sum(~pred & obs_mask))
                return mcar_corrected_jaccard(tp, fp, fn, s=s_hat)

            def ht_fn(pred: np.ndarray, obs_mask: np.ndarray) -> float:
                tp_idx = pred[:n_objects] & labeled_obj
                fn_idx = (~pred[:n_objects]) & labeled_obj
                n_pred = float(np.sum(pred))
                return horvitz_thompson_jaccard(pi_obj[tp_idx], pi_obj[fn_idx], n_pred=n_pred)

            p_naive = _select_threshold_percentile(candidate_scores, is_real, labeled_mask, naive_fn, grid)
            p_mcar = _select_threshold_percentile(candidate_scores, is_real, labeled_mask, mcar_fn, grid)
            p_ht = _select_threshold_percentile(candidate_scores, is_real, labeled_mask, ht_fn, grid)

            records.append(
                {
                    "gamma": float(gamma),
                    "target_s": float(s),
                    "realized_s": s_hat,
                    "oracle_pct": oracle_p,
                    "naive_shift": p_naive - oracle_p,
                    "mcar_shift": p_mcar - oracle_p,
                    "ht_shift": p_ht - oracle_p,
                }
            )
    return records
