# Master Project Specification (`docs/reference/PROJECT_SPEC.md`)

> **Authoritative Single-Source-of-Truth Reference.** Every agent, contributor, and experiment in this repository must treat this document—along with all files placed inside `docs/reference/`—as the primary project specification.

---

## 1. Project Identity & Supervision

- **Project Title:** Master 2 Research Project — *Robust Confidence Estimation for Landmark Detection from Heatmaps* (thesis working title: *Robust Landmark Confidence Estimation Methodology*)
- **Institution & Industrial Partner:** Université Clermont Auvergne (M2 PAR, Institut Pascal) in collaboration with **FittingBox**
- **Author:** Zain Alabidin Shbani
- **Supervisors:** Prof. Thierry Chateau (UCA / Institut Pascal), Xavier Naturel (FittingBox)

---

## 2. Official Problem Statement & Objectives

The FittingBox ocular landmark detector outputs 7 facial eye landmarks per eye crop, spatial heatmaps, per-landmark heuristic confidence scores, and a rule-based open/closed eye-state flag (`*_eyes_states.txt`) derived from distances among the iris bounding box landmarks (`3, 4, 5, 6`).

In practice:
1. The detector's native confidence score `c_1` is poorly calibrated and reflects coarse eye-state contrast more than true spatial localization quality.
2. The rule-based `eyes_states` prediction (`FBX_Detector_Txt`) frequently hallucinates open-eye geometry on closed eyelids (**32.01% False-Open Rate**, `79.40%` Balanced Accuracy on `open/` vs. `closed/`).

**Core Objective:** Replace heuristic detector confidence scores and the crude `3, 4, 5, 6` distance eye-state rule with **calibrated, scale-invariant geometric + heatmap-based uncertainty and eye-state estimation** derived jointly from landmark geometry and spatial-softmax heatmap descriptors ($\mathrm{ERE}_1$, entropy, covariance anisotropy, peak ratios, and heatmap energy $\sum H^2$).

---

## 3. Canonical 7-Point Ocular Topology & Tensor Contracts

Enforced strictly by `EyeDataLoader.validate_shapes` (`src/data_loader.py`) and `extract_open_closed_row` (`src/open_closed_geometry.py`):

| Artifact / Tensor | Shape & Dtype | Frame & Contract |
|---|---|---|
| `heatmaps` | `(64, 64, 7)` per eye, `(N, 64, 64, 7)` batched (`float32`) | `[row=y, col=x, landmark]`, values in `[0, 1]` |
| `final_coords` | `(7, 2)` per eye, `(N, 7, 2)` batched (`float`) | `(x, y)`; `64×64` crop pixels (`[0, 64]`) for `open/` and `closed/` (**full-image pixels** for `ffhq/`) |
| `confidence_scores` | `(7,)` per eye (`float`) | Detector baseline confidence in `[0, 1]` per landmark |
| `eyes_states` | scalar `{0, 1}` in `*_eyes_states.txt` | Detector rule-based prediction (`eye_state_pred`: `0` = closed, `1` = open) — **NOT ground truth** |

### 7-Point Landmark Topology (Avatar Left/Right Convention)
*(In avatar convention, "left" is the avatar's left, appearing on the image-right side of the screen; always verify index alignment rather than assuming screen-space ordering.)*

- **`0`**: Left eye corner (canthus anchor)
- **`1`**: **Iris center** (**primary target** for confidence & localization estimation)
- **`2`**: Right eye corner (canthus anchor)
- **`3`**: Top of iris bounding box
- **`4`**: Right of iris bounding box
- **`5`**: Bottom of iris bounding box
- **`6`**: Left of iris bounding box
- *Geometric invariant:* Points `3, 4, 5, 6` form the iris bounding box around center `1`.

---

## 4. Active Working Scope & Verified Constraints (`open/` + `closed/`)

The active reproducible pipeline operates **exclusively** on the curated `open/` and `closed/` datasets (with **zero `ffhq/` or `ground_truth/` usage**):

- **Dataset Size:** `open/` (`1,795` eyes, `eye_state_gt = 1`) + `closed/` (`1,306` eyes, `eye_state_gt = 0`) = **`N = 3,101` eyes** across **`1,647` unique `subject_id`s** (including cross-split winking subject `044279`, with `044279_L` in `closed/` and `044279_R` in `open/`).
- **Constraint 1 — Independent `64×64` Crop Frames & Intra-Eye Scale Normalization:**
  100% of `open/` and `closed/` `final_coords` lie inside `[0, 64]`, and paired L/R iris centers overlap near the crop center (mean separation `7.49 px`, median `6.11 px`). No shared full-image frame exists, so inter-eye distance $d_2$ cannot be computed and is replaced by intra-eye anatomical scales:
  $$r_{\text{iris}} = \frac{1}{4}\sum_{j \in \{3,4,5,6\}} \|\hat{\boldsymbol{\mu}}_j - \hat{\boldsymbol{\mu}}_1\|_2, \qquad d_{0,2} = \|\hat{\boldsymbol{\mu}}_0 - \hat{\boldsymbol{\mu}}_2\|_2.$$
  Never feed raw `final_coords` or unnormalized pixel distances into any ML model.
- **Constraint 2 — Ground Truth vs. Predicted Eye State:**
  `eye_state_gt` comes strictly from folder membership (`open/` = `1`, `closed/` = `0`). Values inside `*_eyes_states.txt` are `eye_state_pred`.
- **Constraint 3 — Zero `ffhq/` Leakage:**
  `load_open_closed_samples` and all active `02`–`05` scripts load only `("open", "closed")`, enforced by unit tests.
- **Constraint 4 — Zero Subject Leakage in Cross-Validation:**
  All supervised evaluations use **5-fold `GroupKFold` grouped strictly by `subject_id`** so left and right eyes of the same face never split across train and test folds.

### Verified Baseline & Benchmark Anchors

- **Step 1 (Geometry Audit — `outputs/tables/step1_geometry_audit.csv`):**
  - Open vs. Closed means: $r_{\text{iris}} = 9.64$ vs. $9.07$ px; $d_{0,2} = 43.15$ vs. $47.93$ px; $d_{1,\text{decode}}/r_{\text{iris}} = 3.99\%$ vs. $84.19\%$; $\mathrm{ERE}_1 = 2.77$ vs. $18.65$ px; $\sum H_1^2 = 24.48$ vs. $7.53$; $c_1 = 0.6411$ vs. $0.1500$.
- **Step 2 (Confidence & Energy Correlation — `outputs/tables/step2_correlation_covariance.csv`):**
  - Pooled: `heatmap_energy_1` vs. `err_decode_d02_pct` achieves Pearson $r = -0.8377$ ($R^2 = 0.7018$), Spearman $\rho_s = -0.8215$; `conf_1` vs. `err_decode_d02_pct` achieves $\rho_s = -0.8360$, $r = -0.7984$.
- **Step 3 (5-Fold `GroupKFold` ML Benchmark — `outputs/tables/step3_ml_benchmark.csv`):**
  - `FBX_Detector_Txt`: `81.20%` Accuracy, **`79.40%` Balanced Accuracy**, `0.6131` MCC, **`32.01%` False-Open Rate (FPR)**.
  - `Geometry_Only_LR`: `87.04%` Accuracy, `85.90%` Balanced Accuracy, `0.9017` ROC-AUC, `21.29%` FPR.
  - `Heatmap_Energy_Baseline`: `96.00%` Accuracy, `95.64%` Balanced Accuracy, `0.9915` ROC-AUC, `0.0226` ECE.
  - `FBX_Confidence_Threshold_c1`: `97.03%` Accuracy, `97.00%` Balanced Accuracy, `0.9924` ROC-AUC, `0.2357` ECE (uncalibrated).
  - **`Hybrid_LightGBM`:** **`98.39%` Accuracy**, **`98.43%` Balanced Accuracy**, **`0.9670` MCC**, **`0.9969` ROC-AUC**, **`0.9982` PR-AUC**, **`0.0130` ECE**, **`1.30%` FPR** (`17` false opens out of `1,306` closed eyes).

---

## 5. Official Project Specification PDF Location (Placeholder)

- [LUVLi (CVPR 2020) and inter-canthal NME](LUVLi_CVPR2020_NME_Reference.md) documents the original evaluation metric, the single-eye adaptation and the location–uncertainty–visibility framework.

- **Expected location:** `docs/reference/3_projet_confiance_2026.pdf` *(original official FittingBox / UCA Master 2 project PDF specification)*.
- **Current status:** Not yet present in the repository at the time this specification was initialized. Once added to `docs/reference/`, any future session must inspect it alongside `docs/reference/PROJECT_SPEC.md`.
