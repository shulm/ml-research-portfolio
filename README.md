# ML & AI Research Portfolio — David Shulman, PhD

[![CI](https://github.com/shulm/ml-research-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/shulm/ml-research-portfolio/actions/workflows/ci.yml)

**Probabilistic Uncertainty Quantification · Scientific Machine Learning · Rigorous Evaluation & Distribution-Shift Auditing**

[Curriculum Vitae (PDF)](cv/David_Shulman_CV_ML_Research_Scientist.pdf) · [Research Statement](docs/RESEARCH_STATEMENT.md) · [Publications Overview](docs/PUBLICATIONS_OVERVIEW.md) · [Post-PhD Publications (`shulm/post_PhD-Publications`)](https://github.com/shulm/post_PhD-Publications) · [PhD Publications (`shulm/PhD-Publications`)](https://github.com/shulm/PhD-Publications)

---

## Overview

This repository consolidates reusable, tested reference implementations and research summaries from my postdoctoral ML research at the **Scientific Machine Learning Lab, Department of Statistics, University of Haifa** (2023–2026) and my **2026 sole-authored methodological studies** (implemented with AI-assisted coding workflows and human-verified statistical controls), bridging physical modeling, probabilistic forecasting, uncertainty quantification, and rigorous evaluation auditing.

### Core Research Pillars & Selected Results

| Pillar | Problem Addressed | Key Quantitative / Methodological Contributions | Related Papers & Code |
|---|---|---|---|
| **1. Probabilistic Forecasting & UQ Calibration** | Proper scores can look strong while predictive intervals remain underdispersed | Designed **CU-ARNB_Net** (CDC FluSight 2025–26, Columbia–Haifa): Relative WIS `0.73` (27% below baseline) and `94.2%` coverage at the nominal `95%` level. Proved on five-donor thermoelastic ensembles that a correlated generator can win all 8 prespecified fair-CRPS sign tests (`24/24` in 7 comparisons, `21/24` in the 8th) yet exhibit `0.741–0.810` coverage vs. `29/33` reference. Audited singleton-set vs. confidence gating under open-set shift. | [SNCS (`SNCS-D-26-10977`)](https://github.com/shulm/post_PhD-Publications) · [SIVP R1 (`multimodal-har-rgb-imu`)](https://github.com/shulm/multimodal-har-rgb-imu) |
| **2. Grouped Deployment Shift & Leakage Auditing** | Random splits and group confounding inflate benchmark accuracy | Built a matched three-arm (`Metadata`, `Sensor`, `M+X`) evaluation protocol using equal-group MSE across 10 plant-trait benchmarks (`JABE-D-26-00392`). Derived via Cover's theorem when recording-level splits memorize nuisance ($2R \lesssim d$), corroborated on DroneRF (`0.74 → 0.46` macro-F1), acoustic counter-UAS (`EchoHawk`), RGB–thermal segmentation (`PST900`: `32.42` official vs. `51.44` random mIoU), and nano-quadrotors (`arXiv:2607.18482`). | [`no-sensor-target-validity-gate`](https://github.com/shulm/no-sensor-target-validity-gate) · [`spectrahawk`](https://github.com/shulm/spectrahawk) · [`echohawk`](https://github.com/shulm/echohawk) |
| **3. Sparse & Score-Dependent Annotation Bias** | Threshold tuning against partial labels optimizes $F_{\sqrt{s}}$ instead of true Jaccard | Derived MCAR count-corrected Jaccard $\hat{J}$ and direction-aware **Horvitz–Thompson** IPW extension + local non-identifiability theorem. Cut semi-synthetic Cell Tracking Challenge threshold shift from `53.65` to `3.57` percentile pts (`1.35`/`1.12` under calibrated reversed-MNAR on StarDist detections). | [IMAVIS (`IMAVIS-D-26-04075`)](https://github.com/shulm/post_PhD-Publications) · [SSRN 7291675](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7291675) |
| **4. Physics-Guided & Multimodal ML** | Small-$N$ scientific regression and mechanistic validation | Developed two-stage Fickian-diffusion CNN inverse regression for crop quality (*JABES* 2026); led 4 computational-imaging teams (16 participants, KamaTech × Applied Materials Israel) on SEM denoising, segmentation, super-resolution, and single-image diffusion; demonstrated honest falsification when follow-up controls showed a PGNN Laplacian penalty acted as smoothness regularization. | [*JABES* 2026 (`10.1007/s13253-024-00643-9`)](https://github.com/shulm/Physics-Guided-Inverse-Regression-for-Crop-Quality-Assessment) · [`arXiv:2411.10064`](https://arxiv.org/abs/2411.10064) |

---

## Reference Package (`ml_portfolio`)

The `src/ml_portfolio/` package provides self-contained, unit-tested implementations of three core evaluation and uncertainty primitives:

1. **`ml_portfolio.sparse_operating_point`** — `naive_jaccard`, `mcar_corrected_jaccard`, `horvitz_thompson_jaccard`, `exponential_labeling_prob`, and `simulate_operating_point_audit`.
2. **`ml_portfolio.grouped_shift_audit`** — `equal_group_mse`, `equal_group_rmse`, `paired_group_comparison`, and `run_three_arm_grouped_cv` (`LeaveOneGroupOut` vs. naive random `KFold`).
3. **`ml_portfolio.probabilistic_calibration`** — unbiased finite-ensemble `fair_crps`, Bracher et al. `weighted_interval_score` (WIS), `finite_ensemble_coverage`, and `compare_singleton_vs_confidence`.

### Reproducible Benchmark Figures

Running `python examples/run_benchmark_suite.py` reproduces all metrics and figures below (`seed`-fixed, CPU-only, <10 seconds):

- **Sparse Operating-Point Audit (`s = 0.05`):** Under MCAR, naive threshold shift = `+46.0` percentile pts vs. MCAR-corrected `+4.0` pts. Under reversed-MNAR (`gamma = 2.5`), MCAR-corrected shifts to `-21.0` pts while Horvitz–Thompson achieves `-5.0` pts.
- **Grouped Shift & Leakage Audit:** Honest `M+X` equal-group RMSE = `0.773` vs. metadata-only `M` = `1.455` (`46.9%` reduction, group win fraction `1.00`). Naive random CV artificially deflates sensor-only `X` RMSE from `1.522` to `0.469`.
- **Probabilistic Calibration:** At spread scale `0.65`, mean fair CRPS is `0.572` (vs. `0.557` at `0.95`) while finite-ensemble coverage drops to `0.706` vs. `0.879` reference; calibrated WIS = `0.488` vs. overconfident `0.562`.

![Operating-Point Bias Under Sparse & Score-Dependent Annotation](results/fig1_sparse_operating_point.png)
![Three-Arm Deployment-Shift & Leakage Audit](results/fig2_grouped_shift_three_arm.png)
![Uncertainty Quantification: Score-Coverage Divergence & Selective Gating](results/fig3_probabilistic_calibration.png)

---

## Quickstart

```bash
git clone https://github.com/shulm/ml-research-portfolio.git
cd ml-research-portfolio
pip install -e ".[dev]"

pytest -v
python examples/run_benchmark_suite.py
```

Outputs are written to `results/benchmark_summary.md` and `results/fig*.png`.

---

## Repository Structure

```text
ml-research-portfolio/
├── .github/workflows/ci.yml         # Automated pytest + benchmark verification
├── cv/
│   ├── David_Shulman_CV_ML_Research_Scientist.docx
│   └── David_Shulman_CV_ML_Research_Scientist.pdf
├── docs/
│   ├── RESEARCH_STATEMENT.md        # Scientific ML research agenda & translational fit
│   └── PUBLICATIONS_OVERVIEW.md     # Complete synchronized publication & preprint index
├── examples/
│   └── run_benchmark_suite.py       # Reproduces benchmark_summary.md and figures 1–3
├── results/
│   ├── benchmark_summary.md
│   ├── fig1_sparse_operating_point.png
│   ├── fig2_grouped_shift_three_arm.png
│   └── fig3_probabilistic_calibration.png
├── src/ml_portfolio/
│   ├── __init__.py
│   ├── grouped_shift_audit.py
│   ├── probabilistic_calibration.py
│   └── sparse_operating_point.py
├── tests/
│   ├── test_grouped_shift_audit.py
│   ├── test_probabilistic_calibration.py
│   └── test_sparse_operating_point.py
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## Contact

- **David Shulman, Ph.D.** — [david.shulman.research@gmail.com](mailto:david.shulman.research@gmail.com)
- [Google Scholar](https://scholar.google.com/citations?user=SNTjJ6oAAAAJ&hl=en) · [LinkedIn](https://www.linkedin.com/in/david-shulman-751927154/) · [GitHub (`shulm`)](https://github.com/shulm)
