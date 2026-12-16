"""Reproducible benchmark suite generating portfolio metrics and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_portfolio.grouped_shift_audit import run_three_arm_grouped_cv
from ml_portfolio.probabilistic_calibration import (
    compare_singleton_vs_confidence,
    fair_crps,
    finite_ensemble_coverage,
    weighted_interval_score,
)
from ml_portfolio.sparse_operating_point import simulate_operating_point_audit


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def run_fig1_sparse_operating_point() -> str:
    records = simulate_operating_point_audit(
        seed=42,
        n_objects=4000,
        sparsity_rates=(1.0, 0.5, 0.2, 0.1, 0.05),
        gammas=(0.0, 2.5),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300, sharey=True)
    titles = {0.0: "MCAR Annotation (gamma = 0.0)", 2.5: "Reversed-MNAR Annotation (gamma = 2.5)"}
    for ax, gamma in zip(axes, (0.0, 2.5)):
        sub = [r for r in records if r["gamma"] == gamma]
        xs = [r["target_s"] for r in sub]
        ax.plot(xs, [r["naive_shift"] for r in sub], "o-", lw=2, color="#B22222", label="Naive Jaccard")
        ax.plot(xs, [r["mcar_shift"] for r in sub], "s--", lw=2, color="#1F5A8A", label="MCAR-corrected")
        ax.plot(xs, [r["ht_shift"] for r in sub], "^-", lw=2, color="#2E7D32", label="Horvitz-Thompson")
        ax.axhline(0.0, color="#444444", lw=1, ls=":")
        ax.invert_xaxis()
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:.2f}" for x in xs])
        ax.set_xlabel("Labeling rate s (log scale, dense to sparse)")
        ax.set_title(titles[gamma], fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Threshold shift vs. dense oracle (percentile pts)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("Operating-Point Bias Under Sparse & Score-Dependent Annotation", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_sparse_operating_point.png", bbox_inches="tight")
    plt.close(fig)

    mcar_005 = [r for r in records if r["gamma"] == 0.0 and r["target_s"] == 0.05][0]
    mnar_005 = [r for r in records if r["gamma"] == 2.5 and r["target_s"] == 0.05][0]
    return (
        f"- **Sparse Operating-Point Audit (s = 0.05):** Under MCAR, naive threshold shift = "
        f"`{mcar_005['naive_shift']:+.1f}` percentile pts vs. MCAR-corrected `{mcar_005['mcar_shift']:+.1f}` pts. "
        f"Under reversed-MNAR (`gamma = 2.5`), MCAR-corrected shifts to `{mnar_005['mcar_shift']:+.1f}` pts "
        f"while Horvitz-Thompson achieves `{mnar_005['ht_shift']:+.1f}` pts."
    )


def run_fig2_grouped_shift() -> str:
    rng = np.random.default_rng(2026)
    n_groups = 12
    sizes = rng.integers(20, 65, size=n_groups)
    groups = np.concatenate([np.full(sz, g) for g, sz in enumerate(sizes)])
    n = groups.size

    # Metadata drives group baseline; sensor adds genuine within-group physics signal + nuisance
    group_effects = rng.normal(0.0, 2.2, size=n_groups)
    meta = group_effects[groups][:, None] + rng.normal(0.0, 0.15, size=(n, 1))
    latent_signal = rng.normal(0.0, 1.3, size=n)
    nuisance = rng.normal(0.0, 1.2, size=(n_groups, 24))[groups] + rng.normal(0.0, 0.08, size=(n, 24))
    sensor = np.hstack([latent_signal[:, None] + rng.normal(0.0, 0.28, size=(n, 1)), nuisance])
    y = 1.4 * meta[:, 0] + 1.1 * latent_signal + rng.normal(0.0, 0.25, size=n)

    out = run_three_arm_grouped_cv(sensor, meta, y, groups, seed=42)
    arms = ["M", "X", "M+X"]
    grouped_vals = [out["grouped"][a]["rmse_eq"] for a in arms]
    naive_vals = [out["naive"][a]["rmse_eq"] for a in arms]

    x = np.arange(len(arms))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300)
    b1 = ax.bar(x - w / 2, naive_vals, width=w, color="#C97A7E", label="Naive random KFold (leaky)")
    b2 = ax.bar(x + w / 2, grouped_vals, width=w, color="#1B365D", label="Leave-One-Group-Out (honest)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Metadata only (M)", "Sensor only (X)", "Combined (M+X)"])
    ax.set_ylabel("Equal-group RMSE (lower is better)")
    ax.set_title("Three-Arm Deployment-Shift & Leakage Audit (12 Groups)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(max(naive_vals), max(grouped_vals)) * 1.18)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_grouped_shift_three_arm.png", bbox_inches="tight")
    plt.close(fig)

    c = out["contrast_mx_vs_m_grouped"]
    return (
        f"- **Grouped Shift & Leakage Audit:** Honest `M+X` equal-group RMSE = `{c['rmse_eq_candidate']:.3f}` "
        f"vs. metadata-only `M` = `{c['rmse_eq_baseline']:.3f}` (`{100 * c['rel_rmse_eq_reduction']:.1f}%` reduction, "
        f"group win fraction `{c['win_fraction']:.2f}`). Naive random CV artificially deflates sensor-only `X` RMSE "
        f"from `{out['grouped']['X']['rmse_eq']:.3f}` to `{out['naive']['X']['rmse_eq']:.3f}`."
    )


def run_fig3_probabilistic_calibration() -> str:
    rng = np.random.default_rng(7)
    n_obs, m = 1500, 32
    y = rng.normal(0.0, 1.0, size=n_obs)

    scales = np.linspace(0.55, 1.15, 7)
    coverages = []
    crps_vals = []
    for s in scales:
        ens = rng.normal(0.0, s, size=(n_obs, m))
        cov = finite_ensemble_coverage(ens, y, order_low=1, order_high=-2)
        coverages.append(cov["empirical_coverage"])
        crps_vals.append(float(np.mean(fair_crps(ens, y))))
    ref_cov = 29.0 / 33.0

    # WIS sanity check on well-calibrated vs overconfident intervals
    med = np.zeros(n_obs)
    wis_cal = float(np.mean(weighted_interval_score(y, med, {0.5: (-0.674, 0.674), 0.1: (-1.645, 1.645)})))
    wis_over = float(np.mean(weighted_interval_score(y, med, {0.5: (-0.3, 0.3), 0.1: (-0.7, 0.7)})))

    # Open-set singleton vs confidence gating demo (known vs ambiguous bimodal unknown logits)
    n_k, n_u = 400, 200
    logits_k = np.column_stack([rng.normal(2.2, 0.9, n_k), rng.normal(0.0, 0.7, n_k), rng.normal(0.0, 0.7, n_k)])
    # Bimodal unknowns: some near class boundary (high top-2 probability), some low-confidence
    u_a = np.column_stack([rng.normal(1.8, 0.4, n_u // 2), rng.normal(1.6, 0.4, n_u // 2), rng.normal(-0.5, 0.4, n_u // 2)])
    u_b = rng.normal(0.5, 0.9, size=(n_u - n_u // 2, 3))
    logits = np.vstack([logits_k, u_a, u_b])
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    y_cls = np.zeros(n_k + n_u, dtype=int)
    is_known = np.concatenate([np.ones(n_k, dtype=bool), np.zeros(n_u, dtype=bool)])
    gate = compare_singleton_vs_confidence(probs, y_cls, is_known, q_hat=0.62)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)
    l1 = ax1.plot(scales, coverages, "o-", lw=2, color="#1B365D", label="Empirical [X_(2), X_(31)] coverage")
    l2 = ax1.axhline(ref_cov, color="#2E7D32", ls="--", lw=1.5, label=f"Exchangeable ref (29/33 = {ref_cov:.3f})")
    ax1.set_xlabel("Ensemble spread scale (1.0 = well-calibrated)")
    ax1.set_ylabel("Interval coverage")
    ax1.set_title("Finite-Ensemble Coverage vs. Dispersion", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.50, 1.02)
    ax1.grid(alpha=0.25)

    ax1_t = ax1.twinx()
    l3 = ax1_t.plot(scales, crps_vals, "s:", lw=1.8, color="#B22222", label="Mean fair CRPS")
    ax1_t.set_ylabel("Mean fair CRPS", color="#B22222")
    ax1_t.tick_params(axis="y", labelcolor="#B22222")
    ax1_t.set_ylim(0.550, 0.595)

    lines_1 = l1 + [l2] + l3
    labels_1 = [l.get_label() for l in lines_1]
    ax1.legend(lines_1, labels_1, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper right", fontsize=7.8)

    ax2.plot(
        gate["comp_known_correct_rate"],
        gate["comp_unknown_accept_rate"],
        "o-",
        lw=2,
        color="#1B365D",
        label="Singleton-set + confidence",
    )
    ax2.plot(
        gate["conf_known_correct_rate"],
        gate["conf_unknown_accept_rate"],
        "s--",
        lw=2,
        color="#D97706",
        label="Matched confidence-only",
    )
    ax2.set_xlabel("Known-class correct acceptance rate")
    ax2.set_ylabel("Unknown-class false acceptance rate")
    ax2.set_title("Matched-Count Selective Gating Trade-Off", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.suptitle("Uncertainty Quantification: Score-Coverage Divergence & Selective Gating", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_probabilistic_calibration.png", bbox_inches="tight")
    plt.close(fig)

    return (
        f"- **Probabilistic Calibration:** At spread scale `0.65`, mean fair CRPS is `{crps_vals[1]:.3f}` (vs. `{crps_vals[4]:.3f}` "
        f"at `0.95`) while finite-ensemble coverage drops to `{coverages[1]:.3f}` vs. `0.879` reference; "
        f"calibrated WIS = `{wis_cal:.3f}` vs. overconfident `{wis_over:.3f}`."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Run headless (always non-interactive).")
    parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Benchmark Suite Summary",
        "",
        "Generated by `python examples/run_benchmark_suite.py`.",
        "",
        run_fig1_sparse_operating_point(),
        run_fig2_grouped_shift(),
        run_fig3_probabilistic_calibration(),
        "",
    ]
    summary = "\n".join(lines)
    (RESULTS_DIR / "benchmark_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
