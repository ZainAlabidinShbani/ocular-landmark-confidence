# CLAUDE.md

## Mandatory Reference Rule

Before planning, coding, or modifying anything in any future session, **always read [`docs/reference/PROJECT_SPEC.md`](docs/reference/PROJECT_SPEC.md) and check all files inside `docs/reference/` first**.

- Treat `docs/reference/` as the authoritative ground-truth specification for the project (supervisors, problem statement, ocular topology, tensor contracts, active scope, and CV/normalization constraints).
- Never contradict the definitions or constraints in `docs/reference/` without explicit user approval.

## Project context

Master 2 thesis (M2 PAR, Université Clermont Auvergne, in collaboration with FittingBox):
**"Robust Landmark Confidence Estimation Methodology"**. Author: Zain Alabidin Shbani.
Supervisors: Prof. Thierry Chateau, Xavier Naturel.

Goal: estimate how trustworthy each ocular landmark predicted by the FittingBox eye detector is,
starting with **Landmark 1 (iris centre)**. Phase 1 (milestone **15 Nov 2026**) is a reproducible
baseline comparing the detector's own confidence score `c_1` and the heatmap-derived Expected Radial
Error `ERE_1` against measured L2 localisation error.

## Tensor contracts

| Tensor | Shape | Frame / meaning |
|---|---|---|
| `heatmaps` | `(64, 64, 7)` per eye, `(N, 64, 64, 7)` batched | float32, `[row=y, col=x, landmark]`, values in `[0, 1]` |
| `final_coords` | `(7, 2)` per eye, `(N, 7, 2)` batched | `(x, y)`; heatmap pixels for `open`/`closed`, **full-image pixels for `ffhq`** |
| `confidence_scores` | `(7,)` per eye | detector confidence per landmark |

`EyeDataLoader.validate_shapes` and `evaluate_sample` enforce these contracts and raise `ValueError`
on violation. Do not relax them.

Landmark indices: `0` canthus (image-left corner), `1` **iris centre**, `2` canthus (image-right
corner), `3–6` iris contour (top, right, bottom, left).

## Landmark 1 target rules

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

`open`/`closed` have **no human ground truth**: their target is the detector's own `final_coords`.
Only 76 FFHQ faces overlap with `ground_truth/`. In a git worktree, link the dataset from the main
checkout: `New-Item -ItemType Junction -Path data\raw\iris_confidence -Target <main>\data\raw\iris_confidence`.

## Commands (Windows, PowerShell)

```powershell
py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt
pytest                                      # unit tests (pytest.ini sets pythonpath=.)
python scripts/01_baseline_landmark1.py     # full Phase 1 baseline, ~2 min on 12,959 eyes
                                            # options: --data-dir, --output-dir, --input <archive.npz>
```

The baseline writes:
- `outputs/tables/phase1_baseline_landmark1.csv`: headline metrics (`metric,value,unit`)
- `outputs/tables/phase1_baseline_landmark1_by_split.csv`: the same metrics per split
- `outputs/tables/phase1_baseline_landmark1_samples.csv`: per-eye rows (not versioned)
- `outputs/tables/phase1_baseline_landmark1_run_log.csv`: configuration, environment and per-split exclusions (`key,value`)
- `outputs/figures/phase1_landmark1_{risk_coverage,error_scatter,heatmap_distribution}.png` (300 DPI)

Reference output (v1, current code): 12,959 samples / 3,253 evaluable, Spearman ρ −0.821711,
Pearson r −0.811865, AUSE 0.169940, failure AUROC 0.983854, ECE 0.238176, mean ERE_1 9.128851 px.
FFHQ against human annotation: ρ(c_1, e) = +0.110 (p = 0.18), ρ(ERE_1, e) = +0.201 (p = 0.013).
The v0 figures (ρ −0.776421, …) came from two FFHQ bugs fixed in v1; see report §6.1, Table 3.
If a change moves these numbers, say so explicitly in the commit and the report.

## Interpretation pitfalls (see `outputs/reports/phase1_baseline_report.md` §6.2)

1. Pooled metrics mix splits with very different confidence/error levels (Simpson's paradox): the
   pooled ρ and AUROC mostly measure open vs closed eye state. Always report the per-split table.
2. Open/closed errors are self-referenced (soft-argmax vs the detector's refined argmax), not localisation
   error. Only FFHQ `target_source == "annotation"` rows measure true error.
3. The FFHQ ground-truth set is small (152 eyes, 76 faces, 22 failures). Eyes of one face are not independent.

## Conventions

- Python 3.13, NumPy-style type hints, `from __future__ import annotations`.
- Scripts are numbered entry points (`scripts/NN_*.py`); reusable logic lives in `src/`.
- Figures: matplotlib, 300 DPI PNG, Agg backend.
- Never fabricate or hand-edit metric values: tables are produced only by the scripts.
