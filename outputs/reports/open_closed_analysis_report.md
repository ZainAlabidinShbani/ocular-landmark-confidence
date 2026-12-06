# Robust Landmark Confidence Estimation Methodology
## Open/Closed Eye Pipeline Report: Scale-Invariant Geometry, Heatmap Energy, and Leak-Free Classification

| | |
|---|---|
| **Author** | Zain Alabidin Shbani, M2 PAR, Université Clermont Auvergne |
| **Industrial Partner** | FittingBox |
| **Supervisors** | Prof. Thierry Chateau, Xavier Naturel |
| **Dataset Scope** | `open/` (`1,795` eyes) + `closed/` (`1,306` eyes) — $N = 3,101$ eyes, $1,647$ subjects (zero `ffhq` usage) |
| **Reproducible Code** | `src/open_closed_geometry.py`, `scripts/02_open_closed_geometry_audit.py` – `05_generate_methodology_figures.py` |

---

## 1. Executive Summary

This report documents the end-to-end analysis of the FittingBox ocular landmark detector exclusively across the curated **`open/`** (`1,795` eyes, $\mathrm{eye\_state\_gt} = 1$) and **`closed/`** (`1,306` eyes, $\mathrm{eye\_state\_gt} = 0$) splits. By strictly enforcing independent crop-frame scale normalization and leak-free **5-fold `GroupKFold`** cross-validation grouped by `subject_id`, we establish three primary findings:

1. **Crop-Frame Geometry & Scale Normalization:** 100% of `open/` and `closed/` coordinates lie in independent `64×64` crop frames (paired L/R iris centers overlap by `7.49 px` on average), proving that inter-eye distance $d_2$ does not exist and must be replaced by intra-eye anatomical scales: iris radius $r_{\text{iris}}$ (mean `9.40 px`) and inter-canthal distance $d_{0,2}$ (mean `45.16 px`).
2. **Confidence & Heatmap Energy vs. Normalized Error:** Heatmap energy $\sum H_1^2$ (`r = -0.8377`, $R^2 = 0.7018$ vs. $d_{1,\text{decode}}/d_{0,2}$) and detector confidence $c_1$ ($\rho_s = -0.8360$) strongly correlate with scale-normalized error overall, while $\sum H_1^2$ retains superior linear association inside `open/` alone (`r = -0.7072` vs. `-0.5642` for $c_1$).
3. **Historical Hybrid Eye-State Classification:** The detector's rule-based `eyes_states.txt` (`FBX_Detector_Txt`) suffers a **32.01% False-Open Rate** (`418` closed eyes misclassified as open; `79.40%` Balanced Accuracy, `0.6131` MCC). Combining scale-invariant geometry with probabilistic heatmap moments and energy in **`Hybrid_LightGBM_Unnormalized`** raises Balanced Accuracy to **98.43%**, ROC-AUC to **0.9969**, MCC to **0.9670**, improves calibration ECE from **0.2357** ($c_1$) to **0.0130**, and slashes the False-Open Rate to **1.30%** (`17` false opens).

![Pipeline Architecture](../figures/method_02_pipeline_architecture.png)

---

## 2. Dataset & Engineering Constraints

### 2.1 Curated Splits (`open/` + `closed/` Only)

| Split | Eyes | Ground-Truth State (`eye_state_gt`) | Unique `subject_id`s | Frame of `final_coords` |
|---|---:|---:|---:|---|
| `open/` | `1,795` | `1` (open) | `963` | `64×64` crop (`[0, 64]`) |
| `closed/` | `1,306` | `0` (closed) | `685` | `64×64` crop (`[0, 64]`) |
| **Total** | **`3,101`** | `57.88%` open / `42.12%` closed | **`1,647`** *(1 overlap: `044279`)* | **100% inside `[0, 64]`** |

### 2.2 Four Enforced Engineering Invariants

1. **Intra-eye normalization:** The corrected hybrid uses dimensionless spatial features. The historical comparator retains the original ERE and IMC pixel lengths.
2. **Ground Truth vs. Detector Predictions:** `*_eyes_states.txt` is treated strictly as the baseline prediction (`eye_state_pred`), while ground truth (`eye_state_gt`) comes solely from folder membership.
3. **Zero `ffhq` Usage:** `ffhq/` and `ground_truth/` are never loaded anywhere in the pipeline (verified by unit tests).
4. **Zero Subject Leakage in CV:** Subject `044279` has `044279_L` in `closed/` and `044279_R` in `open/`, and `1,453` same-split pairs share a `subject_id`. Grouping `GroupKFold(n_splits=5)` by `subject_id` guarantees disjoint subjects across every train/test split.

---

## 3. Mathematical Formulation

For each eye crop, the detector provides 7 landmarks $\hat{\boldsymbol{\mu}}_0, \dots, \hat{\boldsymbol{\mu}}_6 \in [0, 64]^2$ (where $0, 2$ are canthi, $1$ is iris center, and $3\text{–}6$ are top/right/bottom/left iris bounding box landmarks) and heatmaps $\mathbf{H} \in [0, 1]^{64 \times 64 \times 7}$.

### 3.1 Intra-Eye Anatomical Scales

$$
r_{\text{iris}} = \frac{1}{4}\sum_{j \in \{3,4,5,6\}} \|\hat{\boldsymbol{\mu}}_j - \hat{\boldsymbol{\mu}}_1\|_2,
\qquad
r_v = \frac{1}{2}\|\hat{\boldsymbol{\mu}}_3 - \hat{\boldsymbol{\mu}}_5\|_2,
\qquad
r_h = \frac{1}{2}\|\hat{\boldsymbol{\mu}}_4 - \hat{\boldsymbol{\mu}}_6\|_2,
\qquad
d_{0,2} = \|\hat{\boldsymbol{\mu}}_0 - \hat{\boldsymbol{\mu}}_2\|_2.
$$

### 3.2 Scale-Normalized Error Proxies & Heatmap Descriptors

With spatial softmax $P_1(x,y) \propto \exp(\beta H_1(x,y)/T)$ ($\beta = 10, T = 1$) and soft-argmax mean $\hat{\boldsymbol{\mu}}_1^{\text{HM}} = \sum_{x,y} P_1(x,y)(x,y)^\top$:

$$
d_{1,\text{geom}} = \left\|\hat{\boldsymbol{\mu}}_1^{\text{final}} - \frac{1}{4}\sum_{j=3}^6 \hat{\boldsymbol{\mu}}_j^{\text{final}}\right\|_2,
\qquad
d_{1,\text{decode}} = \left\|\hat{\boldsymbol{\mu}}_1^{\text{HM}} - \hat{\boldsymbol{\mu}}_1^{\text{final}}\right\|_2,
\qquad
\mathrm{ERE}_1 = \sum_{x,y} P_1(x,y)\left\|(x,y)^\top - \hat{\boldsymbol{\mu}}_1^{\text{HM}}\right\|_2.
$$

Each distance $d_1 \in \{d_{1,\text{geom}}, d_{1,\text{decode}}, \mathrm{ERE}_1\}$ is normalized into percentage scale via $\text{error} = \frac{d_1}{d_{\text{norm}}} \times 100\%$ for $d_{\text{norm}} \in \{r_{\text{iris}}, d_{0,2}\}$. Heatmap energy for Landmark 1 is $\sum_{x,y} H_1(x,y)^2$.

![Visual Formula Breakdown](../figures/method_01_geometry_and_formulas.png)

---

## 4. Step 1 Results: Geometry Audit (`outputs/tables/step1_geometry_audit.csv`)

| Metric | Open Mean (Median) | Closed Mean (Median) | All Mean (Median) |
|---|---:|---:|---:|
| $r_{\text{iris}}$ (px) | `9.6406` (`9.5179`) | `9.0677` (`8.5200`) | `9.3993` (`9.3342`) |
| $r_{\text{vert}}$ (px) | `7.9798` (`7.9970`) | `6.3623` (`5.7100`) | `7.2986` (`7.5014`) |
| $r_{\text{horiz}}$ (px) | `11.1888` (`11.0131`) | `10.5555` (`10.4797`) | `10.9221` (`10.9952`) |
| $d_{0,2}$ (px) | `43.1458` (`42.6325`) | `47.9262` (`48.3946`) | `45.1591` (`44.5904`) |
| $d_{1,\text{geom}}$ (px) | `1.3618` (`1.2746`) | `2.9574` (`2.0800`) | `2.0338` (`1.4868`) |
| $d_{1,\text{decode}}$ (px) | `0.3743` (`0.2772`) | `7.2517` (`6.9188`) | `3.2708` (`0.5073`) |
| $\mathrm{ERE}_1$ (px) | `2.7707` (`2.4424`) | `18.6531` (`20.9276`) | `9.4597` (`2.9846`) |
| $d_{1,\text{geom}} / r_{\text{iris}}$ (%) | `14.0849` (`13.1556`) | `31.1244` (`24.9750`) | `21.2612` (`16.3210`) |
| $d_{1,\text{decode}} / r_{\text{iris}}$ (%) | `3.9917` (`2.8567`) | `84.1921` (`75.6260`) | `37.7684` (`5.3830`) |
| $\mathrm{ERE}_1 / r_{\text{iris}}$ (%) | `29.3066` (`25.8409`) | `225.6064` (`214.4787`) | `111.9792` (`32.4429`) |
| $\sum H_1^2$ | `24.4774` (`24.9320`) | `7.5286` (`5.9617`) | `17.3393` (`23.1068`) |
| Detector $c_1$ | `0.6411` (`0.6601`) | `0.1500` (`0.1281`) | `0.4343` (`0.5649`) |

---

## 5. Step 2 Results: Correlation, Covariance & Distribution Analysis

Selected pairs from `outputs/tables/step2_correlation_covariance.csv` (`72` total rows):

| Split | Signal | Error Metric | Cov | Pearson $r$ | Spearman $\rho_s$ | Kendall $\tau$ | MI | $R^2$ | MAE | RMSE | AUSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all` | `conf_1` | `err_decode_r_iris_pct` | `-10.9469` | `-0.7773` | `-0.8336` | `-0.6263` | `0.7630` | `0.6042` | `23.5105` | `33.9803` | `2.2583` |
| `all` | `conf_1` | `err_decode_d02_pct` | `-1.9946` | `-0.7984` | `-0.8360` | `-0.6331` | `0.7640` | `0.6375` | `4.1297` | `5.7688` | `0.3637` |
| `all` | `conf_1` | `err_geom_r_iris_pct` | `-2.4935` | `-0.5396` | `-0.4744` | `-0.3258` | `0.2427` | `0.2911` | `10.1717` | `14.9242` | `4.9905` |
| `all` | `heatmap_energy_1` | `err_decode_r_iris_pct` | `-413.0624` | `-0.8187` | `-0.8197` | `-0.6129` | `0.7568` | `0.6703` | `21.2587` | `31.0149` | `2.1552` |
| `all` | `heatmap_energy_1` | `err_decode_d02_pct` | `-74.9715` | `-0.8377` | `-0.8215` | `-0.6176` | `0.7729` | `0.7018` | `3.6707` | `5.2320` | `0.3761` |
| `open` | `conf_1` | `err_decode_d02_pct` | `-0.0689` | `-0.5642` | `-0.3612` | `-0.2477` | `0.1126` | `0.3183` | `0.5739` | `1.1046` | `0.2137` |
| `open` | `heatmap_energy_1` | `err_decode_d02_pct` | `-2.1521` | `-0.7072` | `-0.2875` | `-0.1971` | `0.1711` | `0.5001` | `0.4835` | `0.9459` | `0.2369` |
| `closed` | `conf_1` | `err_decode_d02_pct` | `-0.5458` | `-0.5505` | `-0.5871` | `-0.4271` | `0.3185` | `0.3030` | `6.7014` | `8.1555` | `2.2680` |
| `closed` | `heatmap_energy_1` | `err_decode_d02_pct` | `-33.6995` | `-0.5945` | `-0.5987` | `-0.4379` | `0.3430` | `0.3534` | `6.4044` | `7.8551` | `2.2097` |

![Confidence and Energy vs Normalized Error](../figures/step2_confidence_vs_error.png)

![Covariance and Correlation Heatmaps](../figures/step2_covariance_correlation_heatmap.png)

---

## 6. Step 3 Results: 5-Fold `GroupKFold` ML Benchmark & Error Analysis

Pooled out-of-fold evaluation across all `3,101` eyes (`outputs/tables/step3_ml_benchmark.csv`):

| Model | Acc | BalAcc | Prec | Recall | Spec | F1 | MCC | ROC-AUC | PR-AUC | LogLoss | Brier | ECE | FPR | FNR | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `FBX_Detector_Txt` | `0.8120` | `0.7940` | `0.7959` | `0.9081` | `0.6799` | `0.8483` | `0.6131` | `0.7940` | `0.7759` | `6.4935` | `0.1880` | `0.1880` | `0.3201` | `0.0919` | `1630 / 888 / 418 / 165` |
| `FBX_Confidence_Threshold_c1` | `0.9703` | `0.9700` | `0.9765` | `0.9721` | `0.9678` | `0.9743` | `0.9392` | `0.9924` | `0.9936` | `0.3381` | `0.0932` | `0.2357` | `0.0322` | `0.0279` | `1745 / 1264 / 42 / 50` |
| `FBX_Confidence_Threshold_mean` | `0.9742` | `0.9734` | `0.9772` | `0.9783` | `0.9686` | `0.9777` | `0.9471` | `0.9955` | `0.9969` | `0.3879` | `0.1122` | `0.2794` | `0.0314` | `0.0217` | `1756 / 1265 / 41 / 39` |
| `Heatmap_Energy_Baseline` | `0.9600` | `0.9564` | `0.9528` | `0.9794` | `0.9334` | `0.9659` | `0.9181` | `0.9915` | `0.9936` | `0.1196` | `0.0301` | `0.0226` | `0.0666` | `0.0206` | `1758 / 1219 / 87 / 37` |
| `Geometry_Only_LR` | `0.8704` | `0.8590` | `0.8574` | `0.9309` | `0.7871` | `0.8926` | `0.7337` | `0.9017` | `0.8666` | `0.3825` | `0.1074` | `0.0690` | `0.2129` | `0.0691` | `1671 / 1028 / 278 / 124` |
| `Hybrid_LightGBM_Unnormalized` | **`0.9839`** | **`0.9843`** | **`0.9904`** | **`0.9816`** | **`0.9870`** | **`0.9860`** | **`0.9670`** | **`0.9969`** | **`0.9982`** | **`0.0788`** | **`0.0143`** | **`0.0130`** | **`0.0130`** | **`0.0184`** | **`1762 / 1289 / 17 / 33`** |
| **`Hybrid_LightGBM`** | `0.9819` | `0.9822` | `0.9882` | `0.9805` | `0.9839` | `0.9843` | `0.9631` | `0.9970` | `0.9983` | `0.0760` | `0.0153` | `0.0142` | `0.0161` | `0.0195` | `1760 / 1285 / 21 / 35` |

The normalized hybrid uses `err_ere_d02_pct` for Landmark 1 ERE, `ere_mean_px / d_02` for mean ERE, and `imc_1 / d_02` for the peak ratio times its normalized separation. Landmark 1 ERE is included once per existing normalization scale. This comparison checks spatial units in the fixed 64×64 crop representation.

Balanced accuracy changed by -0.208850 percentage points. False opens went from 17 to 21 and false closures from 33 to 35. ROC-AUC changed by +0.000098538 and ECE by +0.001209788. Both hybrids use the same LightGBM settings and the same held-out subjects.

![5-Fold GroupKFold ML Evaluation](../figures/step3_ml_evaluation.png)

### Historical hybrid error analysis

The examples and counts below were generated from the published unnormalized hybrid.

- **Closed-Eye False-Open Rescues (`198` eyes):** When the detector hallucinates plausible iris-box geometry on a closed eyelid, both `FBX_Detector_Txt` and `Geometry_Only_LR` predict Open, whereas `Hybrid_LightGBM_Unnormalized` catches the diffuse, low-energy heatmap ($\sum H_1^2 \ll 24$, $\mathrm{ERE}_1 \gg 3$ px) and predicts Closed.
- **Open-Eye False-Closed Rescues (`145` eyes):** When the rule-based detector mistakenly flags an open eye as Closed, `Hybrid_LightGBM_Unnormalized` correctly recovers Open from sharp heatmap peaks and consistent geometry.
- **Remaining Errors (`50` total: `17` FP, `33` FN):** Primarily severely dark, occluded, or ambiguous open-eye crops where the heatmap collapses ($\sum H_1^2 \approx 1.2$, $\mathrm{ERE}_1 > 23$ px).

![Qualitative Error Analysis](../figures/method_03_failure_vs_rescue_cases.png)

---

## 7. Verification & Reproducibility

- **Unit Tests:** `pytest -v` passes **71/71** tests ([tests/test_landmark1_baseline.py](../../tests/test_landmark1_baseline.py) and [tests/test_open_closed_pipeline.py](../../tests/test_open_closed_pipeline.py)), verifying zero `ffhq` usage, similarity invariance of $d_1 / r_{\text{iris}}$ and $d_1 / d_{0,2}$, and strict `GroupKFold` subject isolation.
- **Executed Notebooks:**
  - [01_Open_Closed_Data_and_Geometry_Audit.ipynb](../../notebooks/01_Open_Closed_Data_and_Geometry_Audit.ipynb)
  - [02_Confidence_Error_Correlation_and_Covariance.ipynb](../../notebooks/02_Confidence_Error_Correlation_and_Covariance.ipynb)
  - [03_ML_Benchmark_GroupKFold_and_Error_Analysis.ipynb](../../notebooks/03_ML_Benchmark_GroupKFold_and_Error_Analysis.ipynb)


### Task 1 benchmark reproduction

The run used Python 3.12.4, scikit-learn 1.4.2, LightGBM 4.5.0 and PyArrow 14.0.2. The six previously published models reproduced their out-of-fold labels and probabilities exactly when compared with the pre-Task-1 script. The historical CSV matched to floating-point serialization tolerance.

| Fold | Held-out eyes | Held-out subjects | SHA-256 of sorted held-out subject IDs joined by LF |
|---|---:|---:|---|
| 1 | 621 | 330 | `53123424cb6cb85b116e4ed67a8d2a25314064b98b72ec0bfe201ad7f88891c6` |
| 2 | 620 | 329 | `5eec063aa784a05a9fe9e4ac03057a83d42f00b3e23afd48ec5ebd93a67547c0` |
| 3 | 620 | 329 | `a855c40a1b79cc0edff0035f05e1227f2e0beb264384d9c58634722e17162453` |
| 4 | 620 | 329 | `e188d6ad690368038f9a56d392f05fec096010281b7f4ab9ce8254fbdffe12a8` |
| 5 | 620 | 330 | `cdcf007ff03cd2753e1cb0ba5a0d6e54ddfbde0af0e3296095285a985a4bcd20` |
