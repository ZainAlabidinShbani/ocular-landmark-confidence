# ocular-landmark-confidence

Master's thesis project on confidence estimation for ocular landmark localization.

**Author:** Zain Alabidin Shbani - M2 PAR UCA

**Supervisor:** Prof. Thierry Chateau

## Project structure

- `configs/`: experiment configuration
- `data/`: raw and processed data (excluded from version control)
- `src/`: reusable data loading, normalization, and heatmap-moment utilities
- `scripts/`: reproducible experiment entry points
- `notebooks/`: exploratory analyses
- `outputs/`: generated figures, tables, and reports

## Phase 1 Baseline Roadmap

**Target: 15 Nov 2026**

1. Validate the iris-confidence dataset schema and landmark coordinate conventions.
2. Establish the Landmark 1 (Iris Center) baseline using spatial-softmax Expected Radial Error (ERE_1).
3. Compare detector confidence scores with L2 pixel localization error using Spearman correlation.
4. Record baseline figures and tables in `outputs/` for the thesis report.
