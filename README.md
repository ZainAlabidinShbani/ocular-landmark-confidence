# ocular-landmark-confidence

Master's thesis project on confidence estimation for ocular landmark localization:
**Robust Landmark Confidence Estimation Methodology** (M2 PAR, Université Clermont Auvergne, in collaboration with FittingBox).

**Author:** Zain Alabidin Shbani - M2 PAR UCA

**Supervisors:** Prof. Thierry Chateau, Xavier Naturel

The goal is to estimate how trustworthy each ocular landmark predicted by the FittingBox eye detector
is, starting with **Landmark 1 (iris centre)**.

## Project structure

- `configs/`: experiment configuration
- `data/`: raw and processed data (local only, excluded from version control)
- `src/`: reusable code
  - `data_loader.py`: dataset loading and tensor-contract validation
  - `heatmap_moments.py`: spatial-softmax moments and Expected Radial Error
  - `coordinate_normalizer.py`: inter-canthal scale normalisation
  - `crop_transform.py`: full-image to heatmap-frame transform recovery (FFHQ)
- `scripts/`: reproducible experiment entry points (`NN_*.py`)
- `tests/`: unit tests
- `notebooks/`: exploratory analyses
- `outputs/`: generated figures, tables, and reports

## Phase 1: Landmark 1 baseline (complete)

**Milestone: 15 Nov 2026.** Full write-up:
[outputs/reports/phase1_baseline_report.md](outputs/reports/phase1_baseline_report.md).

### What it does

For each eye, the baseline compares two uncertainty signals with the measured L2 localisation error of
Landmark 1:

- `c_1`: the detector's own confidence score;
- `ERE_1`: the Expected Radial Error from a spatial softmax over heatmap channel 1 (`beta = 10`, `T = 1`).

| Split | Eyes | Evaluable | Target `p_1` |
| --- | ---: | ---: | --- |
| Open | 1,795 | 1,795 | detector `final_coords[1]` (no human label) |
| Closed | 1,306 | 1,306 | detector `final_coords[1]` (no human label) |
| FFHQ | 9,858 | 152 | **human annotation**, mapped into the heatmap frame |
| **Total** | **12,959** | **3,253** | |

Errors are measured in the 64-px heatmap frame and normalised by the inter-canthal distance `d_02`.
A sample is a failure when `e > 1 px` or `e / d_02 > 0.05`.

### Results (v1)

Pooled and per-split metrics, from `outputs/tables/phase1_baseline_landmark1_by_split.csv`:

| Split | n eval | Spearman ρ(c_1, e) | Failure AUROC | AUSE (px) | ECE | Spearman ρ(ERE_1, e) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All (pooled) | 3,253 | −0.822 | 0.984 | 0.170 | 0.238 | +0.824 |
| Open | 1,795 | −0.359 | 0.958 | 0.093 | 0.349 | +0.397 |
| Closed | 1,306 | −0.569 | 0.836 | 1.123 | 0.073 | +0.677 |
| FFHQ (human GT) | 152 | +0.110 (p = 0.18) | 0.382 | 0.351 | 0.362 | +0.201 (p = 0.013) |

### Key findings

1. **The strong pooled metrics are an eye-state effect.** Pooling mixes open and closed eyes, whose
   confidence and error levels differ greatly, so pooled ρ and AUROC mostly measure open vs closed.
   Always read the per-split rows.
2. **`c_1` does not rank true iris-centre error.** On the only human-annotated subset (FFHQ),
   ρ(c_1, e) = +0.110, p = 0.18, AUROC = 0.38.
3. **`c_1` is poorly calibrated.** It is under-confident on open and FFHQ eyes, and well calibrated only
   on closed eyes.
4. **`ERE_1` is the more promising signal.** It correlates positively with error in every split, and
   significantly on human ground truth (ρ = +0.201, p = 0.013).

**Limitations.** Open/closed errors are self-referenced (soft-argmax vs the detector's refined argmax),
not true localisation error. The human ground-truth set is small: 152 eyes from 76 faces, 22 failures,
and the two eyes of one face are not independent.

### Phase 2 priorities

1. Enlarge the human-annotated set (run the detector on all 1,036 annotated FFHQ faces).
2. Report eye-state-stratified metrics as the primary result, with face-level bootstrap CIs.
3. Revisit the failure definition (normalised threshold only, or calibrated to annotation noise).
4. Recalibrate `c_1`, study the β-sensitivity of `ERE_1`, and train a confidence regressor on heatmap
   descriptors.

## Reproducing Phase 1

Requires the dataset under `data/raw/iris_confidence/` (not distributed with this repository).

```powershell
py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pytest                                      # unit tests
python scripts/01_baseline_landmark1.py     # full baseline, about 2 min
```

Outputs:

- `outputs/tables/phase1_baseline_landmark1.csv`: headline metrics
- `outputs/tables/phase1_baseline_landmark1_by_split.csv`: metrics per split
- `outputs/tables/phase1_baseline_landmark1_samples.csv`: per-eye rows
- `outputs/tables/phase1_baseline_landmark1_run_log.csv`: run configuration, package versions and per-split exclusions
- `outputs/figures/phase1_landmark1_{risk_coverage,error_scatter,heatmap_distribution}.png` (300 DPI)
