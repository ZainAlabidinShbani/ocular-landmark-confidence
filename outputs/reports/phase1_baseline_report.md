# Robust Landmark Confidence Estimation Methodology
## Phase 1 Report: Landmark 1 (Iris Centre) Reproducible Baseline

| | |
|---|---|
| **Author** | Zain Alabidin Shbani, M2 PAR, Université Clermont Auvergne |
| **Industrial partner** | FittingBox |
| **Supervisors** | Prof. Thierry Chateau; Xavier Naturel |
| **Milestone** | Phase 1, due 15 November 2026 |
| **Date** | 14 November 2026 |
| **Code** | `scripts/01_baseline_landmark1.py`, `src/` |

---

## 1. Executive summary

**Milestone objectives (15 November 2026).** Phase 1 was scoped to deliver:

1. a validated data pipeline enforcing the tensor contracts $\mathbf{H} \in [0,1]^{64\times64\times7}$ and
   $\mathbf{P} \in \mathbb{R}^{7\times2}$;
2. a reproducible evaluation of Landmark 1 (iris centre) with scale-normalised error;
3. a benchmark of the detector confidence $c_1$ and the heatmap-derived $\mathrm{ERE}_1$ against measured error
   (correlation, sparsification, failure detection, calibration);
4. publication-quality figures and this report.

All four are delivered (§8).

This report documents the reproducible Phase 1 baseline for confidence estimation of
**Landmark 1 (iris centre)**. The pipeline evaluates all $N = 12\,959$ eyes produced by the FittingBox
detector, of which $N_{\text{eval}} = 3\,253$ have a usable target. It compares two uncertainty signals
with the measured L2 localisation error $e_1$:

* the detector's native confidence $c_1$;
* the heatmap-derived **Expected Radial Error** $\mathrm{ERE}_1$, from a spatial softmax over the Landmark 1 heatmap.

On the pooled evaluable set, $c_1$ ranks errors strongly: Spearman $\rho = -0.822$, failure AUROC $= 0.984$,
AUSE $= 0.170$ px. Its calibration is poor: ECE $= 0.238$.

**The central finding is that this pooled performance is an eye-state effect, not localisation
awareness.**

* Within each condition, $|\rho|$ is $0.36$ (open) and $0.57$ (closed).
* On the only human-annotated subset (FFHQ, 152 eyes), $c_1$ carries **no significant information**
  about iris-centre error: $\rho = +0.110$, $p = 0.18$; AUROC $= 0.38$.
* The heatmap-intrinsic $\mathrm{ERE}_1$ shows a weak but significant positive association there:
  $\rho = +0.201$, $p = 0.013$.

This version (v1) corrects two defects in the FFHQ evaluation of the first draft (v0), described in §6.1.
The v0 headline figures are retained in Table 3 for traceability. The Phase 1 deliverable is complete:
a reproducible pipeline, metric tables, 300 DPI figures and a unit-test suite (47 tests passing).

---

## 2. Data and experimental protocol

### 2.1 Dataset

| Split | Eyes | Evaluable | Target $\mathbf{p}_1$ | Frame of `final_coords` |
|---|---:|---:|---|---|
| Open | 1 795 | 1 795 | detector `final_coords[1]` (no human label) | 64-px heatmap |
| Closed | 1 306 | 1 306 | detector `final_coords[1]` (no human label) | 64-px heatmap |
| FFHQ | 9 858 | 152 | **human annotation** (`annotations_pts`) | full image (1024 px) |
| **Total** | **12 959** | **3 253** | | |

Each eye provides $\mathbf{H} \in [0,1]^{64 \times 64 \times 7}$, $\mathbf{P} \in \mathbb{R}^{7 \times 2}$
(`final_coords`) and $\mathbf{c} \in \mathbb{R}^{7}$. Landmarks are indexed $0$ (canthus), $1$ (iris centre),
$2$ (canthus) and $3$–$6$ (iris contour). The human annotations cover landmarks $0$–$2$ for 1 036 faces.
Of these, 76 faces (152 eyes) belong to the FFHQ set processed by the detector.

### 2.2 Protocol

For every eye: (i) validate the tensor contracts; (ii) compute the spatial-softmax moments of
$\mathbf{H}_{:,:,1}$; (iii) express $\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2$ in the 64-px heatmap frame
(§3.5 for FFHQ); (iv) compute pixel and $d_{0,2}$-normalised errors; (v) aggregate metrics, pooled and
per split, with Spearman significance tests.

---

## 3. Mathematical formulation

### 3.1 Spatial softmax

Let $H(x,y)$ be channel 1 on $\Omega = \{0,\dots,63\}^2$. With $\beta = 10$ and $T = 1$,

$$
P_1(x, y) \;=\; \frac{\exp\!\big(\beta\, H(x, y) / T\big)}{\sum_{(u,v) \in \Omega} \exp\!\big(\beta\, H(u, v) / T\big)},
\qquad \sum_{\Omega} P_1 = 1 .
$$

$P_1$ is invariant to additive offsets of $H$. The implementation subtracts $\max H$ for numerical stability.

### 3.2 Moments

$$
\boldsymbol{\mu}_1 = \sum_{\Omega} P_1(x,y)\,\begin{pmatrix} x \\ y \end{pmatrix},
\qquad
\boldsymbol{\Sigma}_1 = \sum_{\Omega} P_1(x,y)\,\big(\mathbf{u}-\boldsymbol{\mu}_1\big)\big(\mathbf{u}-\boldsymbol{\mu}_1\big)^{\!\top},
\quad \mathbf{u} = (x, y)^{\top}.
$$

$\boldsymbol{\mu}_1$ is the soft-argmax prediction. The eigenvalues $\lambda_1 \ge \lambda_2$ of $\boldsymbol{\Sigma}_1$ define the
$k\sigma$ ellipses of Figure 3 and the anisotropy $A_1 = \lambda_1/\lambda_2 \ge 1$ ($A_1 = 1$ for an isotropic
distribution).

**Peak dominance ratio.** Let $m^{(1)} \ge m^{(2)}$ be the heatmap values of the two strongest peaks of
$H$ retained by non-maximum suppression (radius 5 px). Then

$$
\mathrm{PDR}_1 = \frac{m^{(2)}}{m^{(1)}} \in [0, 1].
$$

A value near 0 indicates a single dominant mode; a value near 1 indicates a competing secondary mode.
$A_1$ and $\mathrm{PDR}_1$ are written to the per-sample table and shown in Figure 3, but are not yet
benchmarked as confidence signals (Phase 2).

### 3.3 Expected Radial Error

$$
\mathrm{ERE}_1 \;=\; \mathbb{E}_{\mathbf{u} \sim P_1}\big[\,\lVert \mathbf{u} - \boldsymbol{\mu}_1 \rVert_2\,\big]
\;=\; \sum_{\Omega} P_1(x,y)\,\big\lVert (x,y)^{\top} - \boldsymbol{\mu}_1 \big\rVert_2 \quad [\text{px}].
$$

$\mathrm{ERE}_1$ is the error the network would expect if its own distribution were correct. It is bounded
above by the mean distance to the centre of the uniform distribution on the grid,
$\approx 0.383 \times 64 \approx 24.5$ px. Closed-eye heatmaps approach this bound.

### 3.4 Inter-canthal scale normalisation

$$
d_{0,2} = \lVert \mathbf{p}_0 - \mathbf{p}_2 \rVert_2 > 0, \qquad
e_1 = \lVert \boldsymbol{\mu}_1 - \mathbf{p}_1 \rVert_2 \;[\text{px}], \qquad
\tilde e_1 = \frac{e_1}{d_{0,2}} .
$$

$\tilde e_1$ is invariant to any similarity $\mathbf{u} \mapsto s\mathbf{R}\mathbf{u} + \mathbf{t}$ applied jointly to the
prediction and the landmarks. This is unit-tested over four scales and three rotations.

### 3.5 Full-image to heatmap transform (FFHQ)

FFHQ outputs and annotations are in full-image pixels, and the crop geometry is not stored. It is
recovered per eye as the least-squares similarity $\mathcal{T}(\mathbf{u}) = s\mathbf{R}\mathbf{u} + \mathbf{t}$ that maps the
7 detector coordinates $\mathbf{P}_k$ onto the sub-pixel heatmap peaks $\hat{\mathbf{q}}_k$:

$$
\mathcal{T}^\star = \arg\min_{s, \mathbf{R}, \mathbf{t}} \sum_{k=0}^{6} \big\lVert s\mathbf{R}\mathbf{P}_k + \mathbf{t} - \hat{\mathbf{q}}_k \big\rVert_2^2 ,
\qquad
\hat{\mathbf{q}}_k = \frac{\sum_{\mathbf{u} \in \mathcal{N}_3(\arg\max H_k)} H_k(\mathbf{u})\,\mathbf{u}}{\sum_{\mathbf{u} \in \mathcal{N}_3(\arg\max H_k)} H_k(\mathbf{u})} ,
$$

where $\mathcal{N}_3$ is the $3 \times 3$ window around the argmax. The human annotations of landmarks 0–2
are then mapped as $\mathbf{p}_k = \mathcal{T}^\star(\mathbf{a}_k)$. Eyes whose fit residual exceeds 1 heatmap px
are excluded, since a residual that large means the detector itself failed.

On the 152 annotated eyes:

* fit RMSE has median $0.25$ px and maximum $0.45$ px (no exclusions);
* the recovered rotation is $\approx 0^\circ$ and the scale $\approx 2.4$ image px per heatmap px, i.e. an
  axis-aligned crop;
* the mapped $d_{0,2}$ has median $37.3$ px, consistent with the open split ($42.6$ px).

An affine model reduced the residual only marginally (median $0.23$ px), so the 4-parameter similarity is used.

### 3.6 Evaluation metrics

* **Spearman $\rho$ / Pearson $r$** between $c_1$ and $e_1$. Negative values are desired.
  Two-sided $p$-values are reported per split.
* **AUSE** $= \frac{1}{N}\sum_{k=1}^{N}\big[R_c(k) - R_{\text{oracle}}(k)\big]$, where $R(k)$ is the mean $e_1$ of
  the $k$ samples retained by confidence ($R_c$) or by true error ($R_{\text{oracle}}$).
* **Failure AUROC** for $f = \mathbb{1}[e_1 > 1\,\text{px} \;\lor\; \tilde e_1 > 0.05]$, scored by $-c_1$.
* **ECE**: 10 equal-width bins, comparing $c_1$ with the empirical success rate $\mathbb{1}[\tilde e_1 \le 0.05]$.

---

## 4. Experimental benchmark

**Table 1.** Landmark 1 baseline (v1), pooled over all evaluable eyes.
Source: `outputs/tables/phase1_baseline_landmark1.csv`.

| Metric | Value | Unit | Desired |
|---|---:|---|---|
| Total samples | 12 959 | eyes | |
| Evaluable samples | 3 253 | eyes | |
| Spearman $\rho(c_1, e_1)$ | $-0.821711$ | coefficient | $\to -1$ |
| Pearson $r(c_1, e_1)$ | $-0.811865$ | coefficient | $\to -1$ |
| AUSE | $0.169940$ | px | $\to 0$ |
| Failure AUROC | $0.983854$ | area | $\to 1$ |
| ECE | $0.238176$ | probability | $\to 0$ |
| Mean $\mathrm{ERE}_1$ | $9.128851$ | px | |
| Mean $e_1$ | $3.146242$ | px | |
| Mean $\tilde e_1$ | $0.066837$ | $d_{0,2}$ | |
| Spearman $\rho(\mathrm{ERE}_1, e_1)$ | $0.824144$ | coefficient | $\to +1$ |

---

## 5. Breakdown across splits

**Table 2.** Metrics per split. Source: `outputs/tables/phase1_baseline_landmark1_by_split.csv`.

| Split | $N_{\text{eval}}$ | Failures | $\rho(c_1,e_1)$ [$p$] | $r(c_1,e_1)$ | AUSE (px) | AUROC | ECE | $\overline{\mathrm{ERE}}_1$ (px) | $\bar e_1$ (px) | $\rho(\mathrm{ERE}_1,e_1)$ [$p$] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Open | 1 795 | 52 | $-0.359$ [$10^{-55}$] | $-0.556$ | $0.093$ | $0.958$ | $0.349$ | $2.77$ | $0.37$ | $0.397$ [$10^{-68}$] |
| Closed | 1 306 | 1 252 | $-0.569$ [$10^{-112}$] | $-0.553$ | $1.123$ | $0.836$ | $0.073$ | $18.65$ | $7.25$ | $0.677$ [$10^{-175}$] |
| FFHQ (human GT) | 152 | 22 | $\mathbf{+0.110}$ [$0.18$] | $+0.097$ | $0.351$ | $\mathbf{0.382}$ | $0.362$ | $2.38$ | $0.61$ | $\mathbf{0.201}$ [$0.013$] |
| **Pooled** | **3 253** | **1 326** | $\mathbf{-0.822}$ | $\mathbf{-0.812}$ | $\mathbf{0.170}$ | $\mathbf{0.984}$ | $\mathbf{0.238}$ | $\mathbf{9.13}$ | $\mathbf{3.15}$ | $\mathbf{0.824}$ |

Observations:

* **Open eyes.** Sharp heatmaps (mean $\mathrm{ERE}_1 = 2.77$ px), sub-pixel disagreement and rare
  failures. $c_1$ separates the few failures well (AUROC $0.958$) but is **under-confident**: mean $c_1 \approx 0.64$
  while 99% of eyes satisfy $\tilde e_1 \le 0.05$ (ECE $0.349$).
* **Closed eyes.** Diffuse heatmaps whose $\mathrm{ERE}_1$ approaches the uniform bound; 96% are failures.
  $c_1$ is low (mean $0.15$) and close to the success rate, hence the low ECE.
* **FFHQ against human annotation.** The detector is accurate: $\bar e_1 = 0.61$ heatmap px, about 1.5
  image px, and 98.7% of eyes satisfy $\tilde e_1 \le 0.05$. Yet $c_1$ does not rank these errors: the
  correlation has the wrong sign and is not significant, and AUROC is below chance on 22 failures.
  $\mathrm{ERE}_1$ is the only signal with a significant association, though a weak one.
* **Pooled vs per split.** The pooled $|\rho| = 0.82$ exceeds every within-split value. It is produced by
  the *between-split* contrast: closed eyes have low $c_1$ and high $e_1$, open eyes the reverse. 1 252 of
  the 1 326 pooled failures are closed eyes, so the pooled AUROC mainly measures recognition of eye state.

---

## 6. Corrections and threats to validity

### 6.1 Defects corrected in v1

1. **FFHQ sample pairing.** In `EyeDataLoader.iter_samples`, the FFHQ branch read `sample_id` before
   assigning it. Every heatmap was therefore paired with the previous file's outputs: all 4 859 left
   eyes carried the preceding face's coordinates and confidences, and 70 eyes were dropped. Fixed;
   covered by `test_ffhq_samples_pair_with_their_own_outputs`.
2. **FFHQ coordinate frame.** v0 mapped full-image coordinates through `annotations_box` as if it were
   the 64-px crop. These boxes are iris bounding boxes, about $0.5\,d_{0,2}$ wide, and the result was a
   mapped $d_{0,2}$ of $\sim\!117$ px inside a 64-px frame. v1 recovers the crop transform (§3.5) and scores
   FFHQ against the **human annotations**, which v0 did not use.

**Table 3.** Effect of the corrections on the headline metrics. Open and closed are unchanged; all
differences come from FFHQ.

| Metric | v0 (first draft) | v1 (this report) |
|---|---:|---:|
| Samples / evaluable | 12 889 / 3 251 | 12 959 / 3 253 |
| Spearman $\rho$ | $-0.776421$ | $-0.821711$ |
| Pearson $r$ | $-0.404931$ | $-0.811865$ |
| AUSE (px) | $0.821690$ | $0.169940$ |
| Failure AUROC | $0.955164$ | $0.983854$ |
| ECE | $0.212834$ | $0.238176$ |
| Mean $\mathrm{ERE}_1$ (px) | $9.133005$ | $9.128851$ |
| FFHQ $\bar e_1$ (px) | $16.13$ | $0.61$ |

The pooled metrics *improve* in v1 because the spurious FFHQ errors of up to 290 px are gone. They
should still not be read as evidence of localisation-aware confidence (§6.2).

### 6.2 Remaining limitations

* **Self-referenced targets on Open/Closed.** These splits have no human annotation. $e_1$ there
  measures the gap between the soft-argmax and the detector's refined hard argmax. That gap grows with
  heatmap diffuseness, which also drives $c_1$ and $\mathrm{ERE}_1$, so part of their within-split correlation is
  structural.
* **Small ground-truth sample.** FFHQ provides 152 eyes from 76 faces, including only 22 failures. Eyes
  of the same face are not independent, and the confidence intervals on AUROC are wide.
* **Failure threshold.** $e_1 > 1$ px is strict in the 64-px frame. On FFHQ, 20 of the 22 failures come
  from this pixel criterion alone (only 2 exceed $\tilde e_1 > 0.05$). At about 2.4 image px it is of the
  same order as typical manual-annotation noise. That noise has not been measured on this dataset.
* **Estimated crop transform.** The transform is fitted to detector points. The low residuals (≤ 0.45 px)
  indicate it is accurate, but it is not independent of the detector.
* **$\beta$-sensitivity of $\mathrm{ERE}_1$.** With $\beta = 10$ and peak values below 1, background mass
  dominates $P_1$ on diffuse heatmaps (Figure 3, centre).

---

## 7. Figures

![Figure 1](../figures/phase1_landmark1_risk_coverage.png)

**Figure 1.** *Left:* risk-coverage curves, i.e. the mean $e_1$ of the retained set when samples are
discarded in order of increasing $c_1$ (blue) or of decreasing true error (oracle, dashed). The dotted
line is the expected risk of random rejection, equal to the overall mean $e_1 = 3.15$ px at every coverage.
*Right:* sparsification error $R_c - R_{\text{oracle}}$; its mean is the AUSE ($0.170$ px). The minimum near
60% coverage is where the open and FFHQ eyes (59.9% of the evaluable set) are exhausted and closed eyes
begin to be admitted. Within each block, the ordering by $c_1$ is far from the oracle.

![Figure 2](../figures/phase1_landmark1_error_scatter.png)

**Figure 2.** Measured $e_1$ (log scale) against $c_1$ (left) and $\mathrm{ERE}_1$ (centre), coloured by split. The
pooled correlation is carried by the separation of the open (blue) and closed (orange) clusters. FFHQ
eyes scored against human annotation (green) fall within the open-eye cluster, with no visible trend in $c_1$.
*Right:* calibration curve of $c_1$ against the empirical success rate $\Pr[\tilde e_1 \le 0.05]$, using the
same 10 equal-width bins as the ECE, per split and pooled. Points above the diagonal indicate
under-confidence, which is the case for open and FFHQ eyes at every populated bin.

![Figure 3](../figures/phase1_landmark1_heatmap_distribution.png)

**Figure 3.** The spatial-softmax distribution $P_1$ (log colour scale) for the median-$\mathrm{ERE}_1$ eye of each
split, with $1\sigma$/$2\sigma$/$3\sigma$ covariance ellipses of $\boldsymbol{\Sigma}_1$, the softmax mean $\boldsymbol{\mu}_1$ (×) and the
target $\mathbf{p}_1$ (+; the human annotation for FFHQ). Each panel title also reports $\mathrm{PDR}_1$ and
the anisotropy $A_1$ of the example. The closed-eye example shows background mass
inflating $\boldsymbol{\Sigma}_1$ and pulling $\boldsymbol{\mu}_1$ away from the mode.

**Table 4.** Reproducible artefacts. All tables and figures are produced by the script; none is edited by hand.

| Artefact | Produced by | Content |
|---|---|---|
| `outputs/tables/phase1_baseline_landmark1.csv` | `scripts/01_baseline_landmark1.py` | Table 1 headline metrics |
| `outputs/tables/phase1_baseline_landmark1_by_split.csv` | same | Table 2 per-split metrics |
| `outputs/tables/phase1_baseline_landmark1_samples.csv` | same | one row per eye (regenerated locally, not versioned) |
| `outputs/tables/phase1_baseline_landmark1_run_log.csv` | same | parameters, package versions, samples and exclusions per split |
| `outputs/figures/phase1_landmark1_risk_coverage.png` | same | Figure 1 (300 DPI) |
| `outputs/figures/phase1_landmark1_error_scatter.png` | same | Figure 2 (300 DPI) |
| `outputs/figures/phase1_landmark1_heatmap_distribution.png` | same | Figure 3 (300 DPI) |
| `tests/test_landmark1_baseline.py` | `pytest` | 47 unit tests |

---

## 8. Conclusion and Phase 1 milestone (15 November 2026)

**Delivered.**

* A reproducible end-to-end baseline (`python scripts/01_baseline_landmark1.py`, about 2 min) that
  enforces the $(64,64,7)$ / $(7,2)$ tensor contracts.
* Pooled, per-split and per-sample tables, and three 300 DPI figures.
* A ground-truth evaluation path for FFHQ, based on the recovered crop transform.
* A unit-test suite of 47 passing tests. It covers the tensor contracts, $d_{0,2}$ similarity invariance,
  closed-form spatial-softmax moments and $\mathrm{ERE}_1$, crop-transform recovery, FFHQ pairing and
  ground-truth scoring, the Spearman conventions (monotonic fixtures, average-rank ties, constant and
  insufficient inputs), AUSE/ECE sanity cases, and byte-identical reruns of the tables and run log.
* A run log recording the parameters, package versions and per-split exclusions
  (9 706 FFHQ eyes without human annotation; no crop-fit rejections).

**Findings.**

1. The detector confidence $c_1$ is primarily an **eye-state indicator**. It explains the strong pooled
   metrics but does not rank iris-centre error against human annotation ($\rho = +0.11$, $p = 0.18$).
2. $c_1$ is mis-calibrated against the $\tilde e_1 \le 0.05$ success criterion. It is under-confident on open
   eyes (mean $0.64$ vs 99% success, ECE $0.35$) and on FFHQ (mean $0.62$ vs 98.7%, ECE $0.36$). It is
   well calibrated only on closed eyes (mean $0.150$ vs $14.9\%$).
3. $\mathrm{ERE}_1$ is the more promising signal. It correlates positively with error within every split,
   significantly so on human ground truth ($\rho = 0.20$, $p = 0.013$), which motivates learned confidence
   estimators built on heatmap descriptors.

**Priorities for Phase 2.**

1. Enlarge the human-annotated evaluation set, for example by running the detector on all 1 036
   annotated FFHQ faces rather than the 76 currently overlapping.
2. Report eye-state-stratified metrics as the primary result, with face-level bootstrap confidence intervals.
3. Revisit the failure definition (normalised threshold only, or calibrated to annotation noise).
4. Recalibrate $c_1$ (temperature or isotonic), study the $\beta$-sensitivity of $\mathrm{ERE}_1$, and train a
   confidence regressor on the heatmap descriptors ($\mathrm{ERE}_1$, entropy, anisotropy, peak ratios).

---

### Appendix A. Reproducibility

```powershell
py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pytest
python scripts/01_baseline_landmark1.py
```

Environment: Python 3.13.14, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2,
pytest 9.2.0. Parameters: $\beta = 10$, $T = 1$; NMS radius 5 px with top-3 peaks; peak refinement over a
$3 \times 3$ window; crop-fit rejection threshold of 1 heatmap px.
