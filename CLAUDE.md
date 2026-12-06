# Repository agent instructions

## Mandatory Reference Rule

Before planning, coding, or modifying anything in any future session, **always read [`docs/reference/PROJECT_SPEC.md`](docs/reference/PROJECT_SPEC.md) and check all files inside `docs/reference/` first**.

- Treat `docs/reference/` as the authoritative ground-truth specification for the project (supervisors, problem statement, ocular topology, tensor contracts, active scope, and CV/normalization constraints).
- Never contradict the definitions or constraints in `docs/reference/` without explicit user approval.

Keep `AGENTS.md` and `CLAUDE.md` byte-identical when updating these instructions.

## Mandatory Deliverable & Documentation Rule (Every Task)

For Tasks 4 through 9 and all later milestones, keep the task unchecked until all four deliverables have been produced and verified. Mark the task [x] in the same commit that completes its deliverables. Keep CLAUDE.md and AGENTS.md byte-identical.

1. **Reproducible code and tests.** Put reusable implementation in `src/`, entry points in `scripts/` and relevant regression coverage in `tests/`. Run `pytest` and verify that the whole suite passes. Record reproducible commands, inputs, environment and generated outputs.
2. **Publication-grade figures.** Save 300-DPI figures in `outputs/figures/` for the method or formulas and the quantitative results. Label axes, units, cohorts and conditions. Inspect the final renders for clipping and overlapping labels.
3. **Dedicated executed Jupyter notebook.** Add a milestone notebook in `notebooks/` with `%load_ext autoreload` and `%autoreload 2`. Include complete theoretical background and LaTeX derivations, a step-by-step data and method walkthrough, inline tables and plots, and an error or failure case inspection. Follow every result with a scientific interpretation. Execute the entire notebook from a fresh kernel with `jupyter nbconvert --to notebook --execute --inplace` and commit the saved outputs.
4. **Cumulative project documentation.** Update `outputs/reports/master_project_report.md` and `README.md` with the methodology, exact generated tables, embedded figures, interpretations and limitations. Update `outputs/reports/master_project_report.docx` whenever python-docx is installed. Check links and keep the Markdown and Word versions aligned. Commit these updates with the code, tests, figures and executed notebook.

## Project context

Master 2 thesis, M2 PAR, Université Clermont Auvergne / Institut Pascal and FittingBox.
**"Robust Landmark Confidence Estimation Methodology"**. Author: Zain Alabidin Shbani.
Supervisors are Prof. Thierry Chateau (UCA / Institut Pascal) and Xavier Naturel (FittingBox).

Goal: estimate how trustworthy each ocular landmark predicted by the FittingBox eye detector is,
starting with **Landmark 1 (iris centre)**. Phase 1 (milestone **15 Nov 2026**) established the historical
baseline comparing the detector's own confidence score `c_1` and the heatmap-derived Expected Radial
Error `ERE_1` against detector-coordinate discrepancies and human-annotated localization error, reported separately.

## Current Project Status & Ordered Task To-Do List

### Current checkpoint (6 December 2026)

Task 1 is complete. Both hybrid feature sets were evaluated on the same 3,101 eyes and the original five subject folds. The normalized hybrid achieved 98.2211% balanced accuracy with 21 false opens and 35 false closures. The historical comparator reproduced 98.4299%. Task 2 freezes 151 evaluable FFHQ eyes from 76 faces with nested fit, validation, calibration and test roles. The historical baseline scored 152 eyes and 22 failures. The new audit excludes one matched eye whose heatmap exceeds the specified [0, 1] range, leaving 21 historical failures. Task 3 completed the single-pass descriptor benchmark. All 1,057 eligible channels were dominant single peaks under the fixed rule. Task 4 is the next roadmap item.

| Evidence | Verified result | Interpretation |
|---|---|---|
| Step 1, script 02 | 1,795 open and 1,306 closed eyes, 1,647 subject IDs, 36 columns. All coordinates in independent crop frames. | Folder membership supplies eye state. Geometry and decode residuals measure internal agreement. |
| Step 2, script 03 | Energy vs. decode error divided by inter-canthal distance gives Pearson r = −0.8377 pooled, −0.7072 open, −0.5945 closed. | The 72 comparisons are descriptive. Linear-fit errors use the same observations as the fit. Report each split. |
| Step 3, script 04 | Across five held-out subject folds, the detector rule gives 79.40% balanced accuracy and 418 false opens. The historical hybrid gives 98.43% and 17 false opens, with ECE 0.0130 for the probability of an open eye. | The corrected hybrid uses inter-canthal normalization for ERE and IMC distances. Its ECE for eye state is 0.01425. |
| Historical Landmark 1 baseline, script 01 | 9,858 FFHQ eyes, 152 matched and evaluable from 76 faces, 22 failures. Against human points, Spearman ρ is +0.110 for detector confidence and +0.201 for ERE. | Only this annotated subset measures observed localization error. The old tables, figures and report are available in Git immediately before `57872d5`. The current report is `outputs/reports/open_closed_analysis_report.md`. |

### Rules for every task

- Keep the eye-state pipeline (scripts 02–04 and `scripts/05_generate_methodology_figures.py`), its cache and its folds exclusively on `open/` and `closed/`. Use an explicitly separate annotation-only workflow for future localization experiments. Track the endpoint, prediction definition, score direction, units, target source and exclusions on every results table.
- For supervised comparisons use five-fold `GroupKFold` by `subject_id`. Keep both eyes (including the cross-split wink `044279`), every augmentation, checkpoint prediction and repeated observation of a subject together. Fit preprocessing, thresholds and score selection on development subjects. Reserve disjoint calibration subjects within each outer training fold when fitting a calibrator. Evaluate once on the outer held-out subjects. Report face-clustered uncertainty and subgroup counts.
- Use positive, same-eye, same-frame `r_iris` or `d_02` for lengths and the squared scale for covariance. Keep raw pixels for diagnostics and specified error endpoints. Model features must be available at inference. Use detector-derived scales for features and human canthi for the FFHQ normalized error target. Preserve all seven landmark indices and the avatar-side convention. Verify left/right channels, (x, y) versus [row, col], and flip permutations against registered landmarks before enabling flips.
- Complete and record each acceptance check before advancing. The numbered files below are proposed targets. Derive numerical results from scripts and identify changes to reference metrics in the report and commit.

### Ordered tasks

- [x] **1. Reconcile the eye-state benchmark with the scale contract.**
  Script 04 reuses inter-canthal-normalized Landmark 1 ERE and divides mean ERE and the IMC peak-distance term by the same intra-eye scale. Regression tests verify the feature list, unit rescaling and invalid scales. The benchmark table retains the six historical rows and adds the corrected hybrid. The benchmark report records the fold checksums, environment and metric comparison.
- [x] **2. Establish the human-error evaluation cohort and protocol.**
  Run `scripts/06_ffhq_landmark1_audit.py` before Tasks 3–4. The per-eye `outputs/tables/ffhq_gt_cohort_manifest.csv` records every candidate, its eligibility and one primary exclusion reason when applicable. The `outputs/tables/ffhq_gt_cohort_summary.csv` records counts, distributions and fold sizes. The local `data/processed/ffhq_landmark1_cohort.csv` contains all evaluable eyes and their frozen roles. Read `face_id` as a string to preserve leading zeroes.
  Landmark 1 uses the spatial-softmax mean at β = 10, T = 1. Human point files supply the target and inter-canthal span. A similarity fit maps all seven full-image detector coordinates to the corresponding refined heatmap peaks. The cutoff is 1.0 crop px RMSE. The historical failure event is crop error > 1 px or NME > 5%. Keep normalized success ≤ 5% and crop success < 2 px as separate endpoints.
  Use `outer_test_fold` to identify each face's outer test fold and `outer_<n>_role` to select its role for a given outer run. Five-fold GroupKFold uses face ID on canonical face/eye order. The first and second inner held-out folds supply validation and calibration, respectively. Fit candidate models on `fit`, select methods and temperature on `validation`, estimate any conformal quantile only on `calibration` after freezing the score, and evaluate on `test`. Keep both eyes and all variants of a face together. These partitions were generated with scikit-learn 1.4.2.
  Of 9,858 candidates, 152 eyes have point files and 9,706 are unmatched. The audit records 21 out-of-range heatmaps, 20 among the unmatched eyes. The remaining 9,686 exclusions are missing point files. Subject 00180, avatar-left eye, has a maximum heatmap value of 1.0024996 in channel 2. Script 01 admitted it and counted it as a failure at 1.515823 crop px. Its exclusion accounts for the complete difference from the historical reference counts.
  All 151 evaluable eyes meet the strict 2-crop-px success endpoint. This cohort can support continuous error analysis. Estimating binary discrimination at 2 px requires a cohort with observed errors on both sides of that threshold.
  The point files cover canthi and iris centre (indices 0–2). Iris boxes and 98-point face-landmark files supply context. Contour localization, landmark visibility, and ID/OOD subgroup claims require appropriate labels or independently documented cohorts.
- [x] **3. Complete the single-pass descriptors and multimodal method (PDF §1).**
  `src/single_pass_descriptors.py` implements radial mass and a clipped anisotropic Gaussian fit with defined fallback behavior. `scripts/05_single_pass_multimodal_benchmark.py` evaluates fixed descriptors and Ridge feature-block ablations using the frozen FFHQ folds. The descriptor notebook records the mode rules, fit and scoring definitions. Its radius and peak-separation thresholds refer to the 64×64 crop grid.
  The prevalence table includes all seven channels and reports zero nearby, distant or diffuse cases among 1,057 maps. All four controlled examples pass. The cohort therefore supplies no estimate of the relationship between rare regimes and actual error. The benchmark table reports fold means, per-fold values and pooled face-bootstrap intervals. The local feature block did not improve the held-out Ridge benchmark.
- [ ] **4. Calibrate single-pass scores to observed error (PDF §§1, 5).**
  Add `src/calibration.py`, `scripts/08_calibrate_landmark1.py`, calibration tests and a reliability notebook. Compare fixed temperature, validation-fitted temperature (landmark-specific where supported) and direct empirical score calibration. Keep the point predictor fixed for a confidence-only comparison because temperature preserves the argmax but may move the mean. Evaluate P(error < 2 heatmap px) and the historical normalized success event separately.
  **Accept when** held-out tables and figures show correlation, failure discrimination, risk–coverage/AUSE, reliability, Brier and ECE with face-level intervals. Compare empirical quantile bounds and, where support permits, split-conformal bounds with face-level calibration units, stated coverage target, observed coverage and bound width. Treat conformal bounds as an extension to the brief’s empirical calibration requirement. Document precision limits at 76 faces. Extend to additional annotated landmarks only with sufficient support.
- [ ] **5. Separate visibility from localization uncertainty (PDF §2).**
  In `src/occlusion.py`, `scripts/09_occlusion_study.py`, tests and a case-study notebook, use graded random masks and structured eyelid, hair, glasses, reflection and border occlusions. Rerun the same detector on images or obtain paired detector exports. Compare disappearance, boundary shifts, competing modes and directional spread against neighboring landmark geometry and visible but ambiguous controls.
  **Accept when** tables and figures report separate visibility and localization signals by severity, with the original face and all variants in the same fold. Distinguish synthetic visibility from real annotation and include an invisible but geometrically predictable iris example. Record unavailable inference or labels explicitly.
- [ ] **6. Test image-space consistency and OOD detection (PDF §3).**
  In `src/tta.py`, `scripts/10_tta_study.py` and transform tests, run the detector on two to four reversible image perturbations (translation/crop, scale, rotation, semantic flip when verified, or photometric change). Invert spatial transforms on both coordinates and heatmaps before computing disagreement.
  **Accept when** identity and inverse-mapping tests pass, and matched held-out ID/OOD cohorts compare single-pass spread, TTA dispersion and their combination with pass counts and measured latency. Record domain provenance. Use cached-map warps only for testing inverse transforms.
- [ ] **7. Compare epistemic disagreement (PDF §4).**
  In `src/epistemic.py`, `scripts/11_epistemic_study.py` and tests, inventory accessible independent detector models, checkpoints, stochastic dropout and parameter/feature perturbations. Record detector and run identity for each prediction.
  **Accept when** the available variants yield per-landmark between-pass covariance, within-heatmap covariance and a comparison with TTA and visibility on identical held-out subjects. Check positive-semidefinite covariance and zero disagreement for identical predictions. Document unavailable variants and their access requirements in `outputs/reports/` and reserve conclusions about them for measured runs.
- [ ] **8. Complete the common ocular benchmark (PDF §5 and p. 7).**
  Use `scripts/12_compare_confidence.py`, benchmark tests, a comparison notebook and `outputs/{tables,figures,reports}/`. Apply the frozen protocol to all available methods on the same base detector, landmarks and eligible eyes, identifying the detector variants in the ensemble arm.
  **Accept when** tables pair accuracy of error estimates, failure detection, selective risk, calibration/bound coverage and inference cost with subject counts and uncertainty. Break out ID/OOD, visible/partial/near-total occlusion, head rotation, ambiguous low-contrast contours and external occlusions where labels permit. Mark unsupported cells and quantify sampling limits.
- [ ] **9. Deliver the industrial recommendation and defense.**
  Consolidate runnable commands, environment and generated results in `README.md`, the final notebooks and `outputs/reports/`. Produce the thesis, defense slides and a comparison of robustness, interpretability and measured inference cost for FittingBox.
  **Accept when** every headline number traces to a versioned table and independent rerun, every p. 7 result has evidence or a documented limitation, and the recommendation identifies when to accept, reject or request another inference. Discuss explicit joint position/covariance/visibility learning if post-hoc signals prove inadequate.

## Tensor contracts

| Tensor | Shape | Frame / meaning |
|---|---|---|
| `heatmaps` | `(64, 64, 7)` per eye, `(N, 64, 64, 7)` batched | float32, `[row=y, col=x, landmark]`, values in `[0, 1]` |
| `final_coords` | `(7, 2)` per eye, `(N, 7, 2)` batched | `(x, y)`; heatmap pixels for `open`/`closed`, **full-image pixels for `ffhq`** |
| `confidence_scores` | `(7,)` per eye | detector confidence per landmark |

`EyeDataLoader.validate_shapes` checks batched heatmap and coordinate shapes. `evaluate_sample` and
`extract_open_closed_row` check individual shapes. Preserve the dtype, range and frame contracts above.
Check finite values, numeric ranges and coordinate frames separately.

Landmarks 0 and 2 are the left and right canthus anchors in the reference topology, 1 is the iris
centre, and 3–6 are the top, right, bottom and left iris-box points. Avatar left appears on screen
right in a frontal view. Determine point correspondence from indices and verified overlays.

## Historical Landmark 1 target rules (script 01)

- Prediction `mu_1` = spatial-softmax expectation of heatmap channel 1
  (`src/heatmap_moments.py`, `beta = 10`, `temperature = 1`).
- Target `p_1`, always expressed in the 64-px heatmap frame:
  - `open`/`closed`: the detector's own `final_coords[1]` (`target_source = "detector"`); no human label exists.
  - `ffhq`: the **human annotation** from `annotations_pts` (`target_source = "annotation"`), mapped through
    the crop transform recovered by `src/crop_transform.py`. That transform is a least-squares similarity
    from the 7 full-image `final_coords` onto the 3x3-refined heatmap peaks. Fits with RMSE above
    `MAX_CROP_FIT_RMSE = 1.0` heatmap px are not evaluable.
- Scale normalisation uses the inter-canthal distance `d_02 = ||p_0 - p_2||_2` (Landmark 0 to 2),
  computed in the **same frame** as the error: `e_norm = ||mu_1 - p_1||_2 / d_02`.
  For FFHQ, `p_0` and `p_2` are also the human annotations. `d_02 <= 0` is an error, never silently skipped.
- Failure label: `l2_pixel_error > 1.0 px` **or** `e_norm > 0.05`. ECE "success" uses `e_norm <= 0.05`.
- A sample is *evaluable* when a target exists: always for `open`/`closed`; for `ffhq` only when an
  `annotations_pts` file exists and the crop fit passes (152 eyes from 76 faces).
- `annotations_box` holds **iris** bounding boxes, not crop boxes. Never use them as the crop frame.

## Data (local only, gitignored, never commit)

```
data/raw/iris_confidence/
├── open/    {crop/*.png, heatmaps/*.npy, output/<id>_{final_coords.npy,confidence_scores.txt,eyes_states.txt}}
├── closed/  same layout as open/  (1,306 eyes)
├── ffhq/    {crop,heatmaps}/<bucket>/<id>_{left,right}.*, output/<bucket>/<id>_* (one file per face, both eyes)
└── ground_truth/
    ├── FFHQ_00_01/annotations_box/<id>_{left,right}.txt   2x2 box (top-left, bottom-right), full-image px
    ├── FFHQ_00_01/annotations_pts/<id>_{l,r}_pts.txt      2x3 (x row, y row): landmarks 0, 1, 2
    ├── FFHQ_00_01/landmarks/<id>_landmarks.txt            face landmarks
    └── FFHQ_00_01_images/<id>.png
```

`open`/`closed` have folder-derived eye-state labels. Their only localization target is the detector's own `final_coords`.
Only 76 FFHQ faces overlap with `ground_truth/`. In a git worktree, link the dataset from the main
checkout: `New-Item -ItemType Junction -Path data\raw\iris_confidence -Target <main>\data\raw\iris_confidence`.

## Commands (Windows, PowerShell)

```powershell
py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt
pytest                                      # unit tests (pytest.ini sets pythonpath=.)
python scripts/02_open_closed_geometry_audit.py
python scripts/03_confidence_error_metrics.py
python scripts/04_open_closed_ml_benchmark.py
python scripts/05_generate_methodology_figures.py

# Historical Phase 1 reproduction
python scripts/01_baseline_landmark1.py     # full Phase 1 baseline, ~2 min on 12,959 eyes
                                            # options: --data-dir, --output-dir, --input <archive.npz>
```

Script 01 writes the historical baseline files when run.

- `outputs/tables/phase1_baseline_landmark1.csv`: headline metrics (`metric,value,unit`)
- `outputs/tables/phase1_baseline_landmark1_by_split.csv`: the same metrics per split
- `outputs/tables/phase1_baseline_landmark1_samples.csv`: per-eye rows
- `outputs/tables/phase1_baseline_landmark1_run_log.csv`: configuration, environment and per-split exclusions (`key,value`)
- `outputs/figures/phase1_landmark1_{risk_coverage,error_scatter,heatmap_distribution}.png` (300 DPI)

Historical v1 reference output: 12,959 samples / 3,253 evaluable, Spearman ρ −0.821711,
Pearson r −0.811865, AUSE 0.169940, failure AUROC 0.983854, ECE 0.238176, mean ERE_1 9.128851 px.
FFHQ against human annotation: ρ(c_1, e) = +0.110 (p = 0.18), ρ(ERE_1, e) = +0.201 (p = 0.013).
The v0 figures (ρ −0.776421, …) came from two FFHQ bugs fixed in v1; see the historical report §6.1, Table 3.
If a change moves these numbers, say so explicitly in the commit and the report.

## Interpretation pitfalls

The historical report is available with `git show 57872d5^:outputs/reports/phase1_baseline_report.md` (§6.2).

1. Pooled metrics mix splits with very different confidence/error levels (Simpson's paradox): the
   pooled ρ and AUROC mostly measure open vs closed eye state. Always report the per-split table.
2. Open/closed errors are self-referenced (soft-argmax vs the detector's refined argmax), not localisation
   error. Only evaluable FFHQ `target_source == "annotation"` rows measure error against human points.
3. The FFHQ ground-truth set is small (152 eyes, 76 faces, 22 failures). Eyes of one face are not independent.

## Conventions

- Python 3.13, NumPy-style type hints, `from __future__ import annotations`.
- Scripts are numbered entry points (`scripts/NN_*.py`); reusable logic lives in `src/`.
- Figures: matplotlib, 300 DPI PNG, Agg backend.
- Never fabricate or hand-edit metric values: tables are produced only by the scripts.
