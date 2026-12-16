"""Reference implementations for David Shulman's ML research portfolio."""

from ml_portfolio.grouped_shift_audit import (
    equal_group_mse,
    equal_group_rmse,
    paired_group_comparison,
    pooled_mse,
    run_three_arm_grouped_cv,
)
from ml_portfolio.probabilistic_calibration import (
    compare_singleton_vs_confidence,
    fair_crps,
    finite_ensemble_coverage,
    weighted_interval_score,
)
from ml_portfolio.sparse_operating_point import (
    exponential_labeling_prob,
    horvitz_thompson_jaccard,
    mcar_corrected_jaccard,
    naive_jaccard,
    simulate_operating_point_audit,
)

__all__ = [
    "naive_jaccard",
    "mcar_corrected_jaccard",
    "horvitz_thompson_jaccard",
    "exponential_labeling_prob",
    "simulate_operating_point_audit",
    "equal_group_mse",
    "equal_group_rmse",
    "pooled_mse",
    "paired_group_comparison",
    "run_three_arm_grouped_cv",
    "fair_crps",
    "weighted_interval_score",
    "finite_ensemble_coverage",
    "compare_singleton_vs_confidence",
]
