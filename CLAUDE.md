# Repository agent instructions

## Mandatory Reference Rule

Before planning, coding, or modifying anything in any future session, **always read [`docs/reference/PROJECT_SPEC.md`](docs/reference/PROJECT_SPEC.md) and check all files inside `docs/reference/` first**.

- Treat `docs/reference/` as the authoritative ground-truth specification for the project (supervisors, problem statement, ocular topology, tensor contracts, active scope, and CV/normalization constraints).
- Never contradict the definitions or constraints in `docs/reference/` without explicit user approval.

Keep `AGENTS.md` and `CLAUDE.md` byte-identical when updating these instructions.

## Mandatory Deliverable & Documentation Rule (Every Task)

For Tasks 4 through 9 and all later milestones, keep the task unchecked until all four deliverables have been produced and verified. Mark the task [x] in [TODO.md](TODO.md) in the same commit that completes its deliverables. Keep CLAUDE.md and AGENTS.md byte-identical.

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

## Project roadmap

[TODO.md](TODO.md) is the authoritative tracker for milestone status, objectives, target files, acceptance criteria and experimental constraints. Update its checklist when a milestone meets the Mandatory Deliverable & Documentation Rule. The [master project report](outputs/reports/master_project_report.md) contains the supporting results. The [Task 4 completion](TODO.md#ordered-milestones) is verified [x]. Task 5 is the next milestone.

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
3. The frozen FFHQ cohort has 151 eyes from 76 faces and 21 historical failures. Keep both eyes of each face together during evaluation.

## Conventions

- Python 3.13, NumPy-style type hints, `from __future__ import annotations`.
- Scripts are numbered entry points (`scripts/NN_*.py`); reusable logic lives in `src/`.
- Figures: matplotlib, 300 DPI PNG, Agg backend.
- Never fabricate or hand-edit metric values: tables are produced only by the scripts.
