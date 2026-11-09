# Phase 1 Reproducible Baseline Summary

## Landmark 1: Iris Center

The validated baseline (v1) evaluates 12,959 samples, including 3,253 evaluable samples.
Full write-up: [phase1_baseline_report.md](phase1_baseline_report.md).

### Pooled metrics

- Spearman rho between detector confidence `c_1` and Landmark 1 L2 pixel error: **-0.821711**.
- Pearson r: **-0.811865**.
- Failure detection AUROC: **0.983854**.
- AUSE: **0.169940**, ECE: **0.238176**, mean ERE_1: **9.128851 px**.

### Per-split metrics

| Split | n eval | Spearman rho(c_1, e) | Failure AUROC | AUSE | ECE | Spearman rho(ERE_1, e) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 1,795 | -0.358592 | 0.957831 | 0.093067 | 0.349086 | 0.396658 |
| Closed | 1,306 | -0.568786 | 0.836144 | 1.12301 | 0.072705 | 0.676607 |
| FFHQ (human GT) | 152 | 0.110232 (p = 0.18) | 0.381818 | 0.350812 | 0.362403 | 0.201235 (p = 0.013) |

### Interpretation

- The strong pooled metrics are mainly an **eye-state effect**: they separate open from closed eyes
  rather than ranking localisation error within a condition.
- Against human annotation (FFHQ, 152 eyes from 76 faces), `c_1` carries **no significant information**
  about iris-centre error. The heatmap-derived ERE_1 shows a weak but significant positive association.
- Open/closed errors are self-referenced against the detector's own `final_coords`, not human labels.

### Change from v0

The v0 figures (12,889 samples, rho = -0.776, AUROC = 0.955) came from two FFHQ evaluation defects that
v1 corrects. See report §6.1, Table 3.

The Phase 1 reproducible baseline deliverables for the **15 November 2026** milestone are in place:
pipeline, metric tables, 300 DPI figures and unit tests.
