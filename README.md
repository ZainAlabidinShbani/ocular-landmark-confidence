# ocular-landmark-confidence

Master's thesis project on confidence estimation and eye-state reliability for ocular landmark localization:
**Robust Landmark Confidence Estimation Methodology** (M2 PAR, Université Clermont Auvergne, in collaboration with FittingBox).

**Author:** Zain Alabidin Shbani — M2 PAR UCA  
**Supervisors:** Prof. Thierry Chateau, Xavier Naturel

---

## Project Reference

The canonical single-source-of-truth specification for this project lives in [`docs/reference/`](docs/reference/) — start with [`docs/reference/PROJECT_SPEC.md`](docs/reference/PROJECT_SPEC.md) before reading or modifying code.

---

## Current Status and Data Scope

Tasks 1–4 are complete. The open/closed eye-state benchmark uses 3,101 eyes from 1,647 subjects. The FFHQ localization benchmark uses a separate frozen cohort of 151 human-annotated eyes from 76 faces.

| Task | Verified result |
|---|---|
| 1 — Scale-normalized eye-state hybrid | 98.221088% balanced accuracy versus 98.429938% for the historical hybrid on the same five folds. |
| 2 — FFHQ cohort and frozen protocol | 9,858 candidates, 152 point matches and 151 eligible eyes. Mean Landmark 1 NME is 1.625473% of the human canthus span. |
| 3 — Single-pass descriptors and multimodality | All 1,057 observed channels were dominant single peaks under the fixed rule. All four controlled cases passed. The local feature block did not improve held-out Ridge performance. |
| 4 — Landmark 1 calibration and conformal bounds | Fitted temperature lowered NLL across all five test folds. Fixed ERE led discrimination and selective risk. With 12 calibration faces per fold, 90% face-grouped bounds were finite and 95% bounds were unbounded. |

See the [master project report](outputs/reports/master_project_report.md), [Word version](outputs/reports/master_project_report.docx), and the [project roadmap and task tracker](TODO.md).

The open/closed pipeline uses these engineering constraints.
1. **Independent `64×64` crop frames:** 100% of `open/` and `closed/` coordinates lie in `[0, 64]` (paired L/R iris centers overlap by `7.49 px` mean / `6.11 px` median), so inter-eye distance $d_2$ does not exist and is replaced by intra-eye anatomical scales ($r_{\text{iris}}$ and $d_{0,2}$).
2. **Ground truth from split membership:** `*_eyes_states.txt` stores the detector's rule-based prediction (`eye_state_pred`), not ground truth (`eye_state_gt`).
3. **Zero subject leakage in CV:** Both pipelines use face-disjoint folds. The eye-state benchmark uses **5-fold `GroupKFold`** grouped by `subject_id` (ensuring paired L/R eyes—including winking subject `044279` present in both `closed/` and `open/`—never split across folds).

---

## Repository Structure

```
├── configs/
│   └── config.yaml
├── src/
│   ├── data_loader.py               # Tensor contract validation (64,64,7) / (7,2) and split iterator
│   ├── coordinate_normalizer.py     # Inter-canthal d_02 scale normalization
│   ├── crop_transform.py            # Similarity recovery helpers
│   ├── heatmap_moments.py           # Spatial softmax (β=10, T=1), ERE_1, entropy, Σ_1, PDR, IMC
│   ├── open_closed_geometry.py      # Scale-invariant open/closed geometry & heatmap-energy extraction
│   ├── single_pass_descriptors.py   # Radial mass, Gaussian fit and multimodal rules
│   └── calibration.py              # Spatial temperature and face-level calibration
├── scripts/
│   ├── 01_baseline_landmark1.py     # Legacy Phase 1 baseline script (retained for existing tests)
│   ├── 02_open_closed_geometry_audit.py
│   ├── 03_confidence_error_metrics.py
│   ├── 04_open_closed_ml_benchmark.py
│   ├── 05_generate_methodology_figures.py
│   ├── 05_single_pass_multimodal_benchmark.py
│   ├── 06_ffhq_landmark1_audit.py
│   ├── 06_localization_calibration_benchmark.py
│   └── 07_generate_deliverable_figures.py
├── notebooks/
│   ├── 01_Open_Closed_Data_and_Geometry_Audit.ipynb
│   ├── 02_Confidence_Error_Correlation_and_Covariance.ipynb
│   ├── 03_ML_Benchmark_GroupKFold_and_Error_Analysis.ipynb
│   ├── 04_FFHQ_Cohort_Audit_and_Protocol.ipynb
│   ├── 05_Single_Pass_Descriptors_and_Multimodality.ipynb
│   └── 06_Localization_Calibration_and_Conformal.ipynb
├── tests/
│   ├── test_landmark1_baseline.py
│   ├── test_open_closed_pipeline.py
│   ├── test_single_pass_descriptors.py
│   └── test_calibration.py
└── outputs/
    ├── figures/                     # 300 DPI PNGs (methodology, Step 2, Step 3)
    ├── tables/                      # step1_geometry_audit.csv, step2_*, step3_*
    └── reports/                     # master project report and eye-state analysis
```

---

## Methodology Overview

![Visual Formula Breakdown](outputs/figures/method_01_geometry_and_formulas.png)

![End-to-End Pipeline Architecture](outputs/figures/method_02_pipeline_architecture.png)

Full write-up with embedded figures and diagnostic case studies: [outputs/reports/open_closed_analysis_report.md](outputs/reports/open_closed_analysis_report.md).

---

## Key Results

### Step 1 — Geometry & Scale-Normalized Error Audit (`outputs/tables/step1_geometry_audit.csv`)

| Metric (mean) | Open (`n = 1,795`) | Closed (`n = 1,306`) | All (`N = 3,101`) |
|---|---:|---:|---:|
| Iris radius $r_{\text{iris}}$ (px) | `9.6406` | `9.0677` | `9.3993` |
| Inter-canthal $d_{0,2}$ (px) | `43.1458` | `47.9262` | `45.1591` |
| Geometric error $d_{1,\text{geom}} / r_{\text{iris}}$ (%) | `14.0849` | `31.1244` | `21.2612` |
| Decoding error $d_{1,\text{decode}} / r_{\text{iris}}$ (%) | `3.9917` | `84.1921` | `37.7684` |
| $\mathrm{ERE}_1 / r_{\text{iris}}$ (%) | `29.3066` | `225.6064` | `111.9792` |
| Heatmap energy $\sum H_1^2$ | `24.4774` | `7.5286` | `17.3393` |
| Detector confidence $c_1$ | `0.6411` | `0.1500` | `0.4343` |

### Step 2 — Confidence & Energy vs. Normalized Error (`outputs/tables/step2_correlation_covariance.csv`)

| Split | Signal | Error Metric | Cov | Pearson $r$ | Spearman $\rho_s$ | Kendall $\tau$ | MI | $R^2$ | AUSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `all` | `conf_1` | `err_decode_r_iris_pct` | `-10.9469` | `-0.7773` | `-0.8336` | `-0.6263` | `0.7630` | `0.6042` | `2.2583` |
| `all` | `conf_1` | `err_decode_d02_pct` | `-1.9946` | `-0.7984` | `-0.8360` | `-0.6331` | `0.7640` | `0.6375` | `0.3637` |
| `all` | `heatmap_energy_1` | `err_decode_r_iris_pct` | `-413.0624` | `-0.8187` | `-0.8197` | `-0.6129` | `0.7568` | `0.6703` | `2.1552` |
| `all` | `heatmap_energy_1` | `err_decode_d02_pct` | `-74.9715` | `-0.8377` | `-0.8215` | `-0.6176` | `0.7729` | `0.7018` | `0.3761` |
| `open` | `heatmap_energy_1` | `err_decode_d02_pct` | `-2.1521` | `-0.7072` | `-0.2875` | `-0.1971` | `0.1711` | `0.5001` | `0.2369` |
| `closed` | `heatmap_energy_1` | `err_decode_d02_pct` | `-33.6995` | `-0.5945` | `-0.5987` | `-0.4379` | `0.3430` | `0.3534` | `2.2097` |

### Step 3 — 5-Fold `GroupKFold` ML Benchmark (`outputs/tables/step3_ml_benchmark.csv`)

| Model | Acc | BalAcc | Prec | Recall | Spec | F1 | MCC | ROC-AUC | PR-AUC | LogLoss | Brier | ECE | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FBX_Detector_Txt` | `0.8120` | `0.7940` | `0.7959` | `0.9081` | `0.6799` | `0.8483` | `0.6131` | `0.7940` | `0.7759` | `6.4935` | `0.1880` | `0.1880` | `0.3201` | `0.0919` |
| `FBX_Confidence_Threshold_c1` | `0.9703` | `0.9700` | `0.9765` | `0.9721` | `0.9678` | `0.9743` | `0.9392` | `0.9924` | `0.9936` | `0.3381` | `0.0932` | `0.2357` | `0.0322` | `0.0279` |
| `FBX_Confidence_Threshold_mean` | `0.9742` | `0.9734` | `0.9772` | `0.9783` | `0.9686` | `0.9777` | `0.9471` | `0.9955` | `0.9969` | `0.3879` | `0.1122` | `0.2794` | `0.0314` | `0.0217` |
| `Heatmap_Energy_Baseline` | `0.9600` | `0.9564` | `0.9528` | `0.9794` | `0.9334` | `0.9659` | `0.9181` | `0.9915` | `0.9936` | `0.1196` | `0.0301` | `0.0226` | `0.0666` | `0.0206` |
| `Geometry_Only_LR` | `0.8704` | `0.8590` | `0.8574` | `0.9309` | `0.7871` | `0.8926` | `0.7337` | `0.9017` | `0.8666` | `0.3825` | `0.1074` | `0.0690` | `0.2129` | `0.0691` |
| `Hybrid_LightGBM_Unnormalized` | `0.9839` | `0.9843` | `0.9904` | `0.9816` | `0.9870` | `0.9860` | `0.9670` | `0.9969` | `0.9982` | `0.0788` | `0.0143` | `0.0130` | `0.0130` | `0.0184` |
| `Hybrid_LightGBM` | `0.9819` | `0.9822` | `0.9882` | `0.9805` | `0.9839` | `0.9843` | `0.9631` | `0.9970` | `0.9983` | `0.0760` | `0.0153` | `0.0142` | `0.0161` | `0.0195` |

### FFHQ localization and descriptor results

[Alignment and error distributions](outputs/figures/task2_ffhq_alignment_and_error.png) · [Frozen cohort summary](outputs/tables/ffhq_gt_cohort_summary.csv) · [Regime prevalence](outputs/tables/task3_multimodal_regime_prevalence.csv) · [Held-out correlations and AUSE](outputs/tables/task3_single_pass_descriptor_benchmark.csv)


### Landmark 1 calibration and conformal bounds

On the frozen 151-eye cohort, fixed-temperature ERE achieved P75/P90 AUROC of **0.614811 / 0.649020** and AUSE of **0.600325 NME percentage points**. The fitted-ERE 90% adaptive NME bound covered all eyes in **96.0526%** of faces with mean width **9.644715 NME percentage points**. The false-event count at 2 crop px is zero.

![Task 4 held-out reliability, selective risk and face-grouped interval widths](outputs/figures/task4_calibration_conformal.png)

[Calibration benchmark](outputs/tables/task4_calibration_benchmark.csv) · [Conformal and empirical bounds](outputs/tables/task4_conformal_intervals.csv) · [Temperature fits](outputs/tables/task4_temperature_folds.csv) · [Executed notebook](notebooks/06_Localization_Calibration_and_Conformal.ipynb)

---

## Reproducing the Pipeline

Requires the local dataset under `data/raw/iris_confidence/` (excluded from version control).

```powershell
# 1. Environment (Windows note: pin lightgbm==4.5.0 to avoid 4.7.0 NumPy ABI access violation)
python -m pip install -r requirements.txt
python -m pip install pyarrow nbconvert ipykernel

# 2. Run unit tests (93 tests)
pytest -v

# 3. Reproduce Steps 1–3 & methodology figures
python scripts/02_open_closed_geometry_audit.py
python scripts/03_confidence_error_metrics.py
python scripts/04_open_closed_ml_benchmark.py
python scripts/05_generate_methodology_figures.py

# 4. Freeze the local FFHQ cohort and reproduce descriptor outputs
python scripts/06_ffhq_landmark1_audit.py
python scripts/05_single_pass_multimodal_benchmark.py
python scripts/07_generate_deliverable_figures.py
python scripts/06_localization_calibration_benchmark.py

# 5. Execute all Jupyter notebooks in-place
Get-ChildItem notebooks -Filter *.ipynb | ForEach-Object {
    python -m nbconvert --to notebook --execute --inplace $_.FullName
}
```
