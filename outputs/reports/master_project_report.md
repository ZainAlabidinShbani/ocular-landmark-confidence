# Robust landmark confidence estimation

Cumulative project report for Tasks 1–4

Zain Alabidin Shbani · Université Clermont Auvergne, Institut Pascal, and FittingBox

Supervisors: Prof. Thierry Chateau and Xavier Naturel

## Scope and completed milestones

The open/closed eye-state experiment uses 3,101 eye crops from 1,647 subjects. The FFHQ localization experiment uses 151 eligible eyes from 76 annotated faces. The detector is frozen throughout. Folder membership defines eye state in the first experiment. Human iris points and canthi define observed localization error in the second.

| Task | Completion evidence | Finding |
|---|---|---|
| 1 — Scale-normalized hybrid | Feature-unit tests and a paired five-fold eye-state benchmark | Balanced accuracy was 98.221088% after normalization and 98.429938% for the historical comparator. |
| 2 — FFHQ cohort and frozen protocol | Candidate manifest, alignment diagnostics and face-disjoint role assignments | 151 of the 152 annotation matches passed the data contract. |
| 3 — Single-pass descriptors | Controlled synthetic maps and a held-out descriptor comparison | All 1,057 observed maps were dominant single peaks under the fixed rule. Adding local descriptors did not improve the Ridge results. |
| 4 — Calibration and face-grouped bounds | Five frozen test folds and 12 calibration faces per run | Fitted temperature reduced spatial NLL. Fixed ERE led discrimination. The 95% conformal radius was unbounded. |

The landmark topology, tensor rules and source literature are documented in the [project specification](../../docs/reference/PROJECT_SPEC.md) and [LUVLi reference](../../docs/reference/LUVLi_CVPR2020_NME_Reference.md). The [open/closed analysis](open_closed_analysis_report.md) contains the original geometry, correlation and eye-state experiments.

## Task 1 — Scale-normalized eye-state hybrid

Each fixed eye crop has its own coordinate system. For detector landmarks pⱼ, define the within-eye scale d₀₂ = ‖p₀ − p₂‖₂ and iris radius rᵢ = (1/4) Σⱼ₌₃⁶ ‖pⱼ − p₁‖₂. Under p′ = sRp + t with an orthogonal R, both Euclidean residuals and these scales multiply by s. Their ratios are invariant to a coordinate similarity.

For heatmap cell u, spatial softmax is Pₖ(u) = exp(10Hₖ(u)) / Σᵥ exp(10Hₖ(v)). Its mean is μₖ = Σᵤ uPₖ(u), and EREₖ = Σᵤ Pₖ(u)‖u − μₖ‖₂. The corrected hybrid reuses normalized Landmark 1 ERE and divides seven-channel mean ERE and the IMC peak separation by d₀₂. For the IMC term this gives PDR₁ × ‖q₁ − q₂‖₂ / d₀₂. The published comparator retains the historical pixel lengths.

Both hybrids use the same fixed LightGBM settings and five GroupKFold partitions grouped by subject. Balanced accuracy is (TPR + TNR) / 2. Open-eye probability is the outcome of the reliability analysis.

| Metric (fractions where applicable) | Historical | Normalized | Normalized − historical |
| --- | --- | --- | --- |
| Accuracy | 0.983876169 | 0.981941309 | -0.001934860 |
| Balanced accuracy | 0.984299377 | 0.982210880 | -0.002088497 |
| Precision | 0.990444070 | 0.988208871 | -0.002235198 |
| Sensitivity | 0.981615599 | 0.980501393 | -0.001114206 |
| Specificity | 0.986983155 | 0.983920368 | -0.003062787 |
| F1 | 0.986010073 | 0.984340045 | -0.001670028 |
| MCC | 0.967039067 | 0.963056774 | -0.003982292 |
| ROC-AUC | 0.996859363 | 0.996957902 | +0.000098538 |
| Average precision | 0.998195843 | 0.998258417 | +0.000062574 |
| Log loss | 0.078775959 | 0.076028998 | -0.002746962 |
| Brier score | 0.014349413 | 0.015255323 | +0.000905911 |
| Eye-state ECE | 0.013039772 | 0.014249560 | +0.001209788 |
| False-open rate | 0.013016845 | 0.016079632 | +0.003062787 |
| False-closure rate | 0.018384401 | 0.019498607 | +0.001114206 |

| Actual → predicted | Historical | Normalized | Change |
| --- | --- | --- | --- |
| Closed → closed | 1289 | 1285 | -4 |
| Closed → open | 17 | 21 | +4 |
| Open → closed | 33 | 35 | +2 |
| Open → open | 1762 | 1760 | -2 |

Normalization increased operating-point errors from 50 to 56 and reduced balanced accuracy by 0.208850 percentage points. ROC-AUC rose by 0.000098538. The [full benchmark CSV](../tables/step3_ml_benchmark.csv) contains all seven methods.

![Task 1. ROC and precision–recall curves and confusion matrices on the frozen eye-state folds.](../figures/step3_ml_evaluation.png)

## Task 2 — FFHQ registration and frozen evaluation

The audit inventories detector exports and human point files before any filtering. Configure the full-image-to-crop transform as T(x) = sRx + t. Fit it by least squares over the seven detector landmarks xⱼ and their 3×3-refined heatmap peaks qⱼ. The residual is RMSE = √[(1/7) Σⱼ ‖T(xⱼ) − qⱼ‖₂²], with a 1.0 crop-pixel cutoff. The annotations provide points 0, 1 and 2. Iris boxes corroborate the side pairing.

For the annotated iris centre p₁ and human canthi p₀, p₂, the primary endpoint is NME = 100 × ‖μ₁ − p₁‖₂ / ‖p₀ − p₂‖₂. The numerator and denominator share a coordinate frame. The report retains image- and crop-pixel errors alongside NME. The historical failure event is crop error > 1 pixel or NME > 5%. The crop-success endpoint uses error < 2 pixels.

| Cohort audit | Eyes | Faces |
| --- | --- | --- |
| Candidates | 9858 | 4929 |
| Matched point file | 152 | 76 |
| Unmatched point file | 9706 | 4853 |
| Included | 151 | 76 |
| Primary reason: missing points | 9686 | 4853 |
| Primary reason: heatmap out of range | 21 | 21 |

| Quantity | Mean | Median | P95 | Maximum |
| --- | --- | --- | --- | --- |
| Inter-canthal NME (%) | 1.625473 | 1.466004 | 3.275537 | 5.706957 |
| L2 error (crop px) | 0.599760 | 0.535943 | 1.185339 | 1.975834 |
| L2 error (image px) | 1.486900 | 1.279673 | 3.005861 | 4.597167 |
| Fit RMSE (crop px) | 0.260181 | 0.251652 | 0.354657 | 0.453142 |

Of 21 range exclusions, 20 also lacked point files. One matched heatmap reached 1.0024996 in channel 2. This removes one historical failure and leaves 21 among the 151 evaluable eyes. All admitted eyes passed side and canthus-order checks. All 151 had crop error below 2 px. The cohort has no failures for calibration at that binary threshold.

The five outer test folds contain 16, 15, 15, 15 and 15 faces. Every outer run uses 36 fit and 12 calibration faces. Validation uses 12 faces in the first run and 13 in each other run. Both eyes of a face share a role. The [manifest](../tables/ffhq_gt_cohort_manifest.csv) and [summary CSV](../tables/ffhq_gt_cohort_summary.csv) record the exact assignments and cohort diagnostics.

![Task 2. Full-image and crop alignment for the largest-NME eye, with cohort error distributions.](../figures/task2_ffhq_alignment_and_error.png)

## Task 3 — Single-pass heatmap descriptors

Radial concentration is Mᵣ = Σ Pₖ(u) over cells satisfying ‖u − m‖₂ ≤ r, for r equal to 1.5, 3 or 5 cells and m the refined mode. The local anisotropic approximation is G(u) = A exp[−(u − ν)ᵀLLᵀ(u − ν)/2]. The fit minimizes squared activation residuals with ridge regularization on a clipped 11×11 window. The covariance is (LLᵀ)⁻¹, anisotropy is λ₁/(λ₂ + ε), and orientation follows the major eigenvector modulo π. MSE and KL compare the normalized observed and fitted masses on the shared window. Degenerate fits use regularized local moments.

A competing local maximum must be at least two cells away, reach 70% of the primary peak and remain in a separate component at 90% of its own activation. A separation up to eight cells is nearby. A flat activation, a connected equal-maximum plateau over 16 cells, or near-uniform entropy with broad ERE and no competing mode qualifies as diffuse. Other maps have one dominant peak. Four controlled examples exercise all branches.

| Channel | Dominant | Nearby | Distant | Diffuse |
| --- | --- | --- | --- | --- |
| 0 | 151 | 0 | 0 | 0 |
| 1 | 151 | 0 | 0 | 0 |
| 2 | 151 | 0 | 0 | 0 |
| 3 | 151 | 0 | 0 | 0 |
| 4 | 151 | 0 | 0 | 0 |
| 5 | 151 | 0 | 0 | 0 |
| 6 | 151 | 0 | 0 | 0 |
| all | 1057 | 0 | 0 | 0 |

![Task 3. Controlled regime gallery, observed prevalence and pooled face-bootstrap Ridge intervals.](../figures/task3_single_pass_multimodal.png)

Fixed descriptor signs orient scores toward higher uncertainty. Both geometric lengths and covariance eigenvalues use the detector inter-canthal span, with a squared denominator for covariance. For rank coverage k/n, risk is the mean NME of the k lowest-scored eyes. AUSE averages the risk difference from the oracle error ranking and averages over ties. Ridge ablations fit scaling and regression on fit subjects within each outer fold. The table gives equal-weight fold means.

| Score | Spearman ρ | Pearson r | AUSE (NME pp) |
| --- | --- | --- | --- |
| confidence 1 | -0.108076 | -0.070612 | 0.865021 |
| energy | 0.230128 | 0.292271 | 0.524751 |
| peak height | 0.120434 | 0.225478 | 0.608601 |
| ere over d02 | 0.185570 | 0.273344 | 0.541022 |
| entropy | 0.120195 | 0.214088 | 0.629870 |
| cov lambda1 over d02 sq | 0.196643 | 0.285700 | 0.513789 |
| cov lambda2 over d02 sq | 0.218318 | 0.295098 | 0.490960 |
| cov anisotropy | 0.093128 | 0.025470 | 0.651835 |
| pdr | -0.011082 | -0.015053 | 0.714714 |
| imc over d02 | 0.024149 | 0.083378 | 0.737391 |
| radial mass 1.5 | 0.007138 | 0.081457 | 0.701071 |
| radial mass 3 | 0.104096 | 0.211240 | 0.620976 |
| radial mass 5 | 0.222828 | 0.275133 | 0.572635 |
| gaussian lambda1 over d02 sq | 0.088637 | 0.156614 | 0.635420 |
| gaussian lambda2 over d02 sq | 0.065103 | 0.137589 | 0.663476 |
| gaussian anisotropy | -0.023585 | 0.040383 | 0.702626 |
| gaussian mse | 0.192903 | 0.286379 | 0.597940 |
| gaussian kl | 0.186379 | 0.281879 | 0.599489 |
| competing pdr | Undefined | Undefined | 0.719191 |
| competing distance over d02 | Undefined | Undefined | 0.719191 |
| gaussian axis cos2 | -0.021363 | -0.073178 | 0.749432 |
| gaussian axis sin2 | -0.194836 | -0.206926 | 0.934608 |
| is dominant single | Undefined | Undefined | 0.719191 |
| is nearby competing | Undefined | Undefined | 0.719191 |
| is distant competing | Undefined | Undefined | 0.719191 |
| is diffuse map | Undefined | Undefined | 0.719191 |
| gaussian fallback | Undefined | Undefined | 0.719191 |
| ridge baseline | 0.077906 | 0.180494 | 0.617894 |
| ridge plus local | 0.001835 | 0.006374 | 0.756283 |
| ridge plus multimodal | 0.001835 | 0.006374 | 0.756283 |

![Task 3. Landmark 1 associations and AUSE across the five held-out face folds.](../figures/task3_landmark1_correlations_and_ause.png)

The local Gaussian MSE and five-cell radial mass show modest associations with observed error. The local Ridge block increased AUSE from 0.617894 to 0.756283. Since the regime inputs were constant, adding them produced the same result. The sample contains no observed nearby, distant or diffuse cases for evaluating their predictive value. The [descriptor CSV](../tables/task3_single_pass_descriptor_benchmark.csv) contains every fold, pooled estimates and face-bootstrap intervals.

## Task 4 — Calibration and face-grouped conformal bounds

The calibration benchmark preserves the Task 2 spatial mean m = Σⱼ j p₁(j) as the point prediction. For zⱼ = 10H₁(j), spatial probabilities are pₜ(j) = exp(zⱼ/T) / Σₖ exp(zₖ/T). We fit T on each outer fold's fit and validation faces by minimizing log Σⱼ exp(zⱼ/T) − Σⱼ wⱼzⱼ/T, where bilinear weights wⱼ place the human annotation on the heatmap grid. Positive T preserves the heatmap argmax. ERE at either temperature measures the expected distance from the same frozen point and uses the detector canthus span for feature normalization. The target NME uses the human canthus span.

An increasing isotonic fit maps uncertainty to expected NME and expected crop error. Separate standardized logistic fits estimate exceedance probabilities. For the Gaussian arm, average the development percentile ranks of local MSE and KL. Use negative detector confidence and negative heatmap energy to orient those signals toward greater uncertainty. Native confidence and the two ERE arms rank by the oriented score. The three empirical arms rank by fitted expected NME. The frozen fit and validation roles supply all temperature and empirical calibration parameters. The dedicated calibration role supplies conformal scores.

Probability reliability uses development-only P75/P90 thresholds. The cohort P75/P90 NME cutoffs of 2.136867% and 2.926332%, with 38 and 15 exceedances, supply descriptive discrimination comparisons after held-out predictions are frozen. The 5% NME event has two exceedances. All 151 eyes satisfy crop error < 2 px, so AUROC is undefined at 2 px. The empirical constant probability at that endpoint gives trivial zero ECE and Brier.

| Fold | Fitted T | Fixed test NLL | Fitted test NLL |
| --- | --- | --- | --- |
| 1 | 0.401079 | 2.406290 | 2.073197 |
| 2 | 0.412562 | 2.364735 | 2.029154 |
| 3 | 0.426140 | 2.287689 | 1.837020 |
| 4 | 0.418296 | 2.304546 | 1.856156 |
| 5 | 0.403394 | 2.375589 | 2.052109 |

| Score | P75 AUROC | P90 AUROC | AUSE (NME pp) | Spearman ρ | Pearson r |
| --- | --- | --- | --- | --- | --- |
| FBX confidence | 0.462972 | 0.465196 | 0.913781 | -0.086427 | -0.065364 |
| Fixed ERE | 0.614811 | 0.649020 | 0.600325 | 0.176295 | 0.231117 |
| Fitted ERE | 0.582906 | 0.583333 | 0.727871 | 0.067016 | 0.130938 |
| Energy | 0.576502 | 0.597059 | 0.628643 | 0.156116 | 0.172358 |
| Minor eigenvalue | 0.567303 | 0.573039 | 0.630224 | 0.079445 | 0.193219 |
| Gaussian MSE/KL | 0.562529 | 0.518627 | 0.736251 | 0.052770 | 0.145444 |

| Probability model | P75 ECE | P75 Brier | P90 ECE | P90 Brier |
| --- | --- | --- | --- | --- |
| FBX confidence | 0.016671 | 0.194611 | 0.004146 | 0.094779 |
| Fixed ERE | 0.023523 | 0.192184 | 0.024503 | 0.094471 |
| Fitted ERE | 0.023055 | 0.192955 | 0.003226 | 0.093579 |
| Energy | 0.039355 | 0.198358 | 0.006920 | 0.095082 |
| Minor eigenvalue | 0.022832 | 0.191458 | 0.027631 | 0.091737 |
| Gaussian MSE/KL | 0.029789 | 0.191848 | 0.003327 | 0.094814 |

Fitted T reduced spatial NLL on all five held-out folds. Fixed ERE nevertheless had the highest cohort P75/P90 AUROC and lowest AUSE. The [calibration CSV](../tables/task4_calibration_benchmark.csv) also contains per-fold metrics, expected-NME MAE, the 5% endpoint and face-bootstrap intervals. [Temperature folds](../tables/task4_temperature_folds.csv)

### Error radii and simultaneous face coverage

For eye j of face i, compute error eᵢⱼ in crop pixels or NME units. The constant construction uses scale gᵢⱼ = 1. The adaptive construction uses development-fitted expected error with a floor of 0.1 NME percentage points or 0.05 crop px. Each calibration face contributes one score, sᵢ = maxⱼ(eᵢⱼ/gᵢⱼ). Across m faces, select rank k = ⌈(m + 1)(1 − α)⌉, with infinity when k > m. Multiply the quantile by the test scale to obtain radius r. Report width 2r and count a face as covered only if all its eligible eyes are covered.

With 12 calibration faces in each fold, the 90% conformal rank is 12 and the 95% rank is 13. All 95% conformal radii are therefore infinite, with 100% observed coverage and no useful finite width. The guarantee applies to an exchangeable face in an individual split. Pooled outer-fold coverage below is descriptive, and whole-face bootstrap intervals condition on the fitted OOF predictions.

| 90% bound (% of human canthus span) | Eyes | Faces¹ | Mean radius | Mean width |
| --- | --- | --- | --- | --- |
| Constant | 98.0132% | 96.0526% | 5.214962 | 10.429924 |
| FBX confidence | 97.3510% | 94.7368% | 5.188569 | 10.377138 |
| Fixed ERE | 98.0132% | 96.0526% | 5.002207 | 10.004414 |
| Fitted ERE | 98.0132% | 96.0526% | 4.822358 | 9.644715 |
| Energy | 92.7152% | 88.1579% | 4.269736 | 8.539472 |
| Minor eigenvalue | 97.3510% | 94.7368% | 4.942572 | 9.885144 |
| Gaussian MSE/KL | 97.3510% | 94.7368% | 4.974610 | 9.949220 |

| 90% bound (crop px) | Eyes | Faces¹ | Mean radius | Mean width |
| --- | --- | --- | --- | --- |
| Constant | 98.6755% | 97.3684% | 1.807176 | 3.614353 |
| FBX confidence | 98.0132% | 96.0526% | 1.805945 | 3.611889 |
| Fixed ERE | 98.0132% | 96.0526% | 1.871071 | 3.742142 |
| Fitted ERE | 98.6755% | 97.3684% | 1.807650 | 3.615301 |
| Energy | 94.0397% | 89.4737% | 1.472268 | 2.944535 |
| Minor eigenvalue | 97.3510% | 94.7368% | 1.845775 | 3.691551 |
| Gaussian MSE/KL | 98.6755% | 97.3684% | 1.790156 | 3.580312 |

¹ A face is covered when every eligible eye is within its radius.

For NME, adaptive fitted ERE narrows the mean width from 10.429924 to 9.644715 percentage points at the same observed face coverage of 96.0526%. Adaptive energy narrows both units further and covers 88.1579% of faces in NME units and 89.4737% in crop pixels. Development-only empirical score-tertile quantiles at 90% cover 71.05–82.89% of faces across the methods and units. These empirical quantiles carry no face-level coverage guarantee. The [interval CSV](../tables/task4_conformal_intervals.csv) includes eye-weighted and face-weighted summaries, face-bootstrap intervals, ranks, unbounded counts and empirical comparisons.

![Task 4. Held-out reliability, selective risk and face coverage versus bound width.](../figures/task4_calibration_conformal.png)

Running the [benchmark script](../../scripts/06_localization_calibration_benchmark.py) recreates the results and local OOF case tables. The [executed calibration notebook](../../notebooks/06_Localization_Calibration_and_Conformal.ipynb) contains the derivations, fold audit and missed-bound examples.

The approach adapts spatial temperature scaling from [McCouat and Voiculescu](https://openaccess.thecvf.com/content/CVPR2022/papers/McCouat_Contour-Hugging_Heatmaps_for_Landmark_Detection_CVPR_2022_paper.pdf), empirical error binning from [Schobs et al.](https://arxiv.org/abs/2203.02351) and conformal keypoint sets from [Yang and Pavone](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Object_Pose_Estimation_With_Statistical_Guarantees_Conformal_Keypoint_Detection_and_CVPR_2023_paper.html).

## Reproduction and current checkpoint

Use the [README reproduction commands](../../README.md#reproducing-the-pipeline). The executed notebooks preserve theory, tables, plots and case inspections for [geometry](../../notebooks/01_Open_Closed_Data_and_Geometry_Audit.ipynb), [confidence and error](../../notebooks/02_Confidence_Error_Correlation_and_Covariance.ipynb), [eye-state classification](../../notebooks/03_ML_Benchmark_GroupKFold_and_Error_Analysis.ipynb), [FFHQ alignment and protocol](../../notebooks/04_FFHQ_Cohort_Audit_and_Protocol.ipynb) and [single-pass descriptors](../../notebooks/05_Single_Pass_Descriptors_and_Multimodality.ipynb).

Task 4 is complete. Task 5 will evaluate visibility and localization uncertainty separately. The zero-failure 2-px endpoint and small calibration groups limit the interpretation of Task 4.
