# Research Statement — David Shulman, PhD

**Focus:** *Trustworthy Scientific Machine Learning: Uncertainty Quantification, Validated Inference Under Distribution Shift, and Multimodal Physical Modeling*

---

## 1. Research Thesis

Modern machine learning systems frequently look accurate on random cross-validation splits or aggregate proper scores while failing silently under deployment shift, partial ground truth, or uncalibrated uncertainty. My research combines **statistical theory, mechanistic physical modeling, and reproducible empirical auditing** to answer three questions central to high-stakes scientific and biomedical R&D:

1. **When does an ML prediction actually generalize beyond group identity, recording artifacts, or non-sensor metadata?**
2. **Are predictive uncertainty intervals genuinely calibrated—not merely ranked well by an aggregate score?**
3. **How should we select operating points and fuse multimodal evidence when annotations are sparse, biased, or partially missing?**

Following my PhD in experimental Physical Engineering (Ariel University, 2018–2023—focused on experimental optics/magnetometry, capillary mechanics, and inverse physical modeling), I have spent 3+ years focused on machine learning R&D through postdoctoral research in the Scientific Machine Learning Lab (Department of Statistics, University of Haifa, 2023–2026) alongside 2026 sole-authored methodological studies, building end-to-end pipelines spanning physical regression, probabilistic forecasting, uncertainty quantification, and rigorous evaluation methodology.

---

## 2. Core Research Pillars

### Pillar I: Probabilistic Forecasting & Uncertainty Calibration
- **Epidemiological forecasting (CDC FluSight 2025–26, Columbia–Haifa collaboration):** Designed and implemented **CU-ARNB_Net**, combining an autoregressive core with a residual neural network and negative-binomial distributional outputs across weekly US state-level horizons. Evaluated rigorously via Weighted Interval Score (WIS) and interval coverage (`Relative WIS = 0.73`, 27% below baseline; `95% prediction interval coverage = 94.2%`).
- **Distributional scores vs. interval calibration (`SNCS-D-26-10977`, sole-authored, under review 2026):** Showed on five-donor stochastic heat-source generators propagated through plane-strain thermoelasticity that a correlated residual generator can win virtually all prespecified fair-CRPS sign tests (`24/24` in seven tests, `21/24` in the eighth) while still suffering substantial undercoverage (`0.741–0.810` vs. the `29/33` exchangeable reference). This motivates joint reporting of proper scores alongside explicit empirical interval coverage and spread diagnostics.
- **Calibrated selective prediction (`SIVP` Revision R1, sole-authored, `fcd80db1`):** Audited composite singleton-set + confidence gating against matched-count confidence-only thresholding on multimodal RGB–IMU activity recognition (`UTD-MHAD`), demonstrating that rejection geometry depends sensitively on fusion rule (arithmetic vs. normalized-product) and operating point.

### Pillar II: Distribution Shift, Data Leakage & Experimental Protocol Auditing
- **Grouped deployment shift & admissible no-sensor baselines (`JABE-D-26-00392`, sole-authored, under review 2026):** Formulated a matched three-arm evaluation protocol—Metadata-only (`M`), Sensor-only (`X`), and Combined (`M+X`)—under group-disjoint outer/inner validation and equal-group MSE (`MSE_eq`), paired group win fractions, and 90th-percentile tail group risks across ten plant-trait benchmarks. Exposed cases where treatment metadata or acquisition dates dominate apparent sensor gains, and quantified how few-label biological-unit calibration alters cross-domain transfer conclusions.
- **Theory and measurement of recording-level leakage (2026 sole-authored studies: `arXiv:2607.01025`, `arXiv:2606.29589`, `arXiv:2607.18482`, `SSRN 7291693`, `SSRN 7518520`):** Used Cover's function-counting theorem to prove why segment-level random splits memorize recording identity when recordings $R$ are scarce relative to feature dimension $d$ ($2R \lesssim d$), corroborated on DroneRF (macro-F1 collapsing from `0.74` to `0.46` under leave-one-recording-out) and acoustic counter-UAS detection (`EchoHawk`). Audited RGB–thermal segmentation (`PST900`: `32.42` official vs. `51.44` random-split mIoU with zero duplicate files, disqualifying `dHash` via within-training null calibration), thermal pedestrian detection (`KAIST`), and pre-registered nano-quadrotor dynamics (reporting a negative confirmatory result when the 95% interval `[-0.0735, 0.0011]` m crossed zero).

### Pillar III: Operating-Point Selection & Identifiability Under Partial Labels
- **Sparse & score-dependent annotation bias (`IMAVIS-D-26-04075`, sole-authored, `SSRN 7291675`):** Proved that naive Jaccard optimization under missing-completely-at-random (MCAR) labeling at rate $s$ optimizes $F_{\sqrt{s}}$ instead of true Jaccard, inflating selected detector thresholds. Derived an MCAR count correction and a direction-aware **Horvitz–Thompson inverse-probability-weighted** estimator for score-dependent (MNAR) labeling, cutting semi-synthetic Cell Tracking Challenge threshold error from `53.65` to `3.57` percentile points (`1.35`/`1.12` under calibrated reversed-MNAR). Formalized a local non-identifiability theorem proving why a small densely labeled calibration subset or validated background model is necessary in real-world biological or clinical screening.

### Pillar IV: Physics-Guided & Multimodal Representation Learning
- **Physics-guided inverse regression (*JABES* 2026, DOI `10.1007/s13253-024-00643-9`):** Co-developed a two-stage CNN with MIGAL that recovers latent moisture fields constrained by Fick's second law of diffusion before predicting laboratory crop quality, delivering the largest gains in small-data regimes.
- **Honest validation of physics penalties (`arXiv:2411.10064` & follow-up):** Built adaptive physics-guided networks evaluated on 2D PDE simulations and 41,000+ thermal images, then performed follow-up mechanistic controls revealing that the Laplacian penalty behaved as smoothness regularization rather than true PDE enforcement—demonstrating commitment to revising conclusions when evidence warrants it.
- **Physical modeling & optical metrology (PhD, Ariel University, 2018–2023):** Conducted experimental physical-engineering research (laser optics, magnetometry, capillary fluid profiles, Python/OpenCV acquisition) and analytical inverse modeling (Biot–Savart, Young–Laplace, interferometry theory), yielding seven peer-reviewed journal papers (five sole-authored).

---

## 3. Translational Relevance to Pharmaceutical & Scientific R&D

The methodological challenges I study map directly to pharmaceutical and life-science ML workflows:
- **Cohort, site, and assay shift:** My grouped-shift and three-arm metadata-vs-measurement decomposition directly addresses whether multimodal biomarkers or imaging features genuinely add signal over clinical metadata across unseen trial sites or cohorts.
- **Partial, noisy, or biased ground truth:** My Horvitz–Thompson and identifiability results apply directly whenever labels are available only for biopsied, adjudicated, or instrumented subpopulations.
- **Decision-ready uncertainty & expert feedback:** My work on fair CRPS, WIS, interval calibration, and selective abstention targets reliable decision support under uncertainty, complemented by hands-on experience designing evaluation rubrics, guiding four computational-imaging teams (KamaTech × Applied Materials Israel, 16 participants), and integrating agentic AI coding workflows with strict human verification.
