# Ocular landmark confidence roadmap

> **Current status · 6 December 2026**
>
> Tasks 1–4 are complete and verified. The scale-normalized `Hybrid_LightGBM` reached **98.22% balanced accuracy**. The **151-eye FFHQ cohort** and its evaluation protocol are frozen. The single-pass descriptors and **four-regime multimodal classifier** passed controlled verification. Task 4 verified held-out calibration and face-grouped conformal coverage. **93 tests passed.**

> **Next Up: Task 5**
>
> Separate visibility from localization uncertainty. Establish detector rerun access or obtain paired exports for graded occlusion experiments, keeping every variant with its source face.

This is the authoritative milestone tracker. The [project specification](docs/reference/PROJECT_SPEC.md) defines the scientific scope. The [master project report](outputs/reports/master_project_report.md) records methods and verified results. Paths under unchecked milestones are proposed targets.

## Constraints for every milestone

- Keep the open/closed eye-state pipeline, its feature cache and its folds separate from the human-annotated FFHQ localization workflow. Record each endpoint, prediction convention, score direction, units, target source and exclusions.
- Use five-fold `GroupKFold` by subject or face. Keep both eyes and all variants, repeats, augmentations and checkpoint predictions from each face together. Fit models and preprocessing on fit faces, select methods and thresholds on validation faces, and reserve disjoint calibration faces for calibration quantities. Evaluate only on outer test faces. Report face-clustered uncertainty and subgroup counts.
- Use positive, same-eye, same-frame `r_iris` or `d_02` for lengths and the squared scale for covariance. Use detector-derived scales for model inputs and human canthi for the FFHQ NME target. Preserve all seven landmark indices, the avatar-side convention and the distinction between `(x, y)` and `[row, col]`.
- Follow the [Mandatory Deliverable & Documentation Rule](AGENTS.md#mandatory-deliverable--documentation-rule-every-task). Check off a milestone in the commit that includes its verified code and tests, 300-DPI figures, executed notebook, and master report and README updates. Generate numerical results from scripts and document changes to reference metrics.

## Ordered milestones

- [x] **Task 1 — Reconcile the eye-state benchmark with the scale contract.**
  - **Objective.** Measure how normalizing spatial feature lengths changes performance against the historical hybrid on the same cohort.
  - **Files.** Code `src/open_closed_geometry.py`. Script `scripts/04_open_closed_ml_benchmark.py`. Tests `tests/test_open_closed_pipeline.py`. Notebooks `01_Open_Closed_Data_and_Geometry_Audit.ipynb` through `03_ML_Benchmark_GroupKFold_and_Error_Analysis.ipynb` in `notebooks/`. Figures `outputs/figures/method_01_geometry_and_formulas.png` and `outputs/figures/step3_ml_evaluation.png`.
  - **Acceptance and leakage checks.** Verify feature units, rescaling and invalid-scale handling. Evaluate both hybrids on the same five subject folds and 3,101 open/closed eyes. Preserve both rows and confusion counts in the [benchmark CSV](outputs/tables/step3_ml_benchmark.csv). Verified balanced accuracy is 98.22% versus 98.43% historically.

- [x] **Task 2 — Establish the human-error evaluation cohort and protocol.**
  - **Objective.** Measure iris-centre localization against human points in a consistent crop frame and freeze independent evaluation roles before benchmarking scores.
  - **Files.** Code `src/crop_transform.py` and `src/coordinate_normalizer.py`. Script `scripts/06_ffhq_landmark1_audit.py`. Tests `tests/test_landmark1_baseline.py`. Notebook `notebooks/04_FFHQ_Cohort_Audit_and_Protocol.ipynb`. Figure `outputs/figures/task2_ffhq_alignment_and_error.png`.
  - **Acceptance and leakage checks.** Reconcile all 9,858 candidates in the [manifest](outputs/tables/ffhq_gt_cohort_manifest.csv). Of 152 annotation matches, 151 eyes from 76 faces are eligible. The heatmap for avatar-left eye `00180` exceeded the [0, 1] range, accounting for the difference between 21 and 22 historical failures. Validate side assignment, canthus order and similarity fit with a cutoff of 1.0 crop px RMSE. Read `face_id` as a string and use `outer_test_fold` and `outer_<n>_role` in the regenerated local `data/processed/ffhq_landmark1_cohort.csv`. Use the fixed Landmark 1 spatial-softmax mean at β = 10 and T = 1. Keep historical failure (> 1 crop px or NME > 5%), normalized success (NME ≤ 5%) and crop success (< 2 px) distinct.

- [x] **Task 3 — Complete single-pass descriptors and multimodal handling.**
  - **Objective.** Test whether radial concentration, fitted Gaussian shape or well-separated maxima add information about human-measured error.
  - **Files.** Code `src/single_pass_descriptors.py` and `src/heatmap_moments.py`. Script `scripts/05_single_pass_multimodal_benchmark.py`. Tests `tests/test_single_pass_descriptors.py`. Notebook `notebooks/05_Single_Pass_Descriptors_and_Multimodality.ipynb`. Figures `outputs/figures/task3_single_pass_multimodal.png` and `outputs/figures/task3_landmark1_correlations_and_ause.png`.
  - **Acceptance and leakage checks.** Verify all four synthetic regimes, radial masses, crop-edge Gaussian recovery and fallback behavior. Compare fixed descriptors and Ridge feature blocks on the frozen FFHQ folds, fitting preprocessing and models only on fit faces. The [prevalence table](outputs/tables/task3_multimodal_regime_prevalence.csv) shows 1,057 dominant maps and zero nearby, distant or diffuse cases. The [benchmark](outputs/tables/task3_single_pass_descriptor_benchmark.csv) contains fold means, per-fold values and face-bootstrap intervals. The local feature block did not improve held-out Ridge performance.

- [x] **Task 4 — Calibrate single-pass scores to observed error.**
  - **Objective.** Determine whether a post-hoc score can predict observed Landmark 1 error, rank unreliable predictions and support probability or error bounds.
  - **Files.** Code `src/calibration.py`. Script `scripts/08_calibrate_landmark1.py`. Tests `tests/test_calibration.py`. Notebook `notebooks/06_Localization_Calibration_and_Conformal.ipynb`. Figure `outputs/figures/task4_calibration_conformal.png`.
  - **Acceptance and leakage checks.** Compare fixed temperature, validation-fitted temperature and direct empirical score calibration. Keep the point predictor fixed for confidence-only comparisons because temperature can move the spatial mean. Use the frozen face roles and report correlations, failure discrimination where defined, risk–coverage/AUSE, reliability, Brier and ECE with face-level intervals. Report the 2-px and normalized success endpoints separately and flag the lack of negative examples at 2 px. Compare empirical quantile bounds and, where support permits, face-level split-conformal bounds with coverage targets, observed coverage and bound width. Freeze the score before computing calibration quantiles and document precision limits at 76 faces.
  - **Verified result.** Fitted temperature improved spatial NLL on all five held-out folds. Fixed ERE led discrimination and selective risk. With 12 calibration faces, 90% conformal bounds were finite and 95% bounds were unbounded. [Calibration results](outputs/tables/task4_calibration_benchmark.csv) · [Interval results](outputs/tables/task4_conformal_intervals.csv)

- [ ] **Task 5 — Separate visibility from localization uncertainty.**
  - **Objective.** Test whether visibility cues distinguish a geometrically predictable but hidden iris from a visible, ambiguous localization.
  - **Target files.** Code `src/occlusion.py`. Script `scripts/09_occlusion_study.py`. Tests `tests/test_occlusion.py`. Notebook `notebooks/07_Occlusion_and_Visibility.ipynb`. Figures `outputs/figures/task5_occlusion_examples.png` and `outputs/figures/task5_visibility_by_severity.png`.
  - **Acceptance and leakage checks.** Rerun the same detector on graded random and structured eyelid, hair, glasses, reflection and border masks, or use paired detector exports. Compare disappearance, boundary shifts, competing modes and directional spread against neighboring geometry and visible-but-ambiguous controls. Group the original face and all variants together. Report visibility and localization separately by severity, distinguish synthetic visibility from human annotation, and document unavailable inference or labels.

- [ ] **Task 6 — Test image-space consistency and OOD detection.**
  - **Objective.** Test whether prediction disagreement under reversible image changes adds information beyond single-pass spread, particularly on out-of-distribution (OOD) inputs.
  - **Target files.** Code `src/tta.py`. Script `scripts/10_tta_study.py`. Tests `tests/test_tta.py`. Notebook `notebooks/08_Test_Time_Augmentation.ipynb`. Figures `outputs/figures/task6_inverse_alignment.png` and `outputs/figures/task6_ood_and_latency.png`.
  - **Acceptance and leakage checks.** Rerun inference on two to four reversible spatial or photometric perturbations. Invert transforms on coordinates and heatmaps and verify landmark permutations before using flips. Pass identity and inverse-mapping tests. Compare single-pass spread, TTA dispersion and their combination on matched held-out in-domain and OOD cohorts. Keep variants with the source face. Record domain provenance, pass counts and measured latency. Use cached-map warps only for inverse-transform tests.

- [ ] **Task 7 — Compare epistemic disagreement.**
  - **Objective.** Determine whether disagreement across detector models or stochastic passes provides complementary uncertainty information.
  - **Target files.** Code `src/epistemic.py`. Script `scripts/11_epistemic_study.py`. Tests `tests/test_epistemic.py`. Notebook `notebooks/09_Epistemic_Disagreement.ipynb`. Figures `outputs/figures/task7_covariance_examples.png` and `outputs/figures/task7_epistemic_comparison.png`.
  - **Acceptance and leakage checks.** Inventory accessible models, checkpoints, stochastic dropout and parameter or feature perturbations. Record detector and run identity. Estimate per-landmark between-pass and within-heatmap covariance and compare with TTA and visibility on identical held-out faces. Test positive-semidefinite covariance and zero disagreement for identical predictions. Keep all runs of a face together and document unavailable variants and their access requirements.

- [ ] **Task 8 — Complete the common ocular benchmark.**
  - **Objective.** Compare available confidence measures under a common protocol to establish accuracy, robustness and inference-cost trade-offs.
  - **Target files.** Reuse the evaluation code from Tasks 4–7 in `src/`. Script `scripts/12_compare_confidence.py`. Tests `tests/test_compare_confidence.py`. Notebook `notebooks/10_Common_Ocular_Benchmark.ipynb`. Figures `outputs/figures/task8_common_benchmark.png` and `outputs/figures/task8_subgroup_and_cost_comparison.png`.
  - **Acceptance and leakage checks.** Evaluate on matched eligible eyes and landmarks with frozen roles, identifying detector variants in ensemble comparisons. Report error estimation, failure detection, selective risk, calibration or bound coverage, inference cost, subject counts and uncertainty. Report in-domain/OOD, visibility and occlusion severity, head rotation, ambiguous contours and external occlusion where documented labels permit. Mark unsupported cells and quantify sampling limits.

- [ ] **Task 9 — Deliver the industrial recommendation and defense.**
  - **Objective.** Turn measured accuracy, robustness, interpretability and cost into a defensible decision policy for FittingBox and a reproducible thesis record.
  - **Target files.** Reuse the validated code in `src/` and numbered entry points in `scripts/`. Notebook `notebooks/11_Thesis_Reproduction.ipynb`. Figures `outputs/figures/task9_operating_policy.png` and `outputs/figures/task9_robustness_cost_summary.png`. Deliver the thesis and defense materials in `outputs/reports/` and consolidate reproduction commands in `README.md`.
  - **Acceptance and leakage checks.** Trace every headline result to a versioned table and independent rerun on frozen evaluation roles. Cover each expected result on p. 7 of the brief with evidence or a documented limitation. Base the accept, reject or request another inference policy on reported operating points frozen before test evaluation. Discuss joint position, covariance and visibility learning if post-hoc signals prove inadequate.
