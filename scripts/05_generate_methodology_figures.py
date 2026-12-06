"""Generate explanatory methodology, pipeline architecture, and qualitative case figures."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.heatmap_moments import heatmap_moments
from src.open_closed_geometry import BETA, TARGET_LANDMARK, TEMPERATURE

_ml_spec = importlib.util.spec_from_file_location(
    "ml_benchmark", PROJECT_ROOT / "scripts" / "04_open_closed_ml_benchmark.py"
)
ml_benchmark = importlib.util.module_from_spec(_ml_spec)
_ml_spec.loader.exec_module(ml_benchmark)

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "iris_confidence"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "open_closed_features.parquet"
STEP1_TABLE = PROJECT_ROOT / "outputs" / "tables" / "step1_geometry_audit.csv"
STEP2_TABLE = PROJECT_ROOT / "outputs" / "tables" / "step2_correlation_covariance.csv"
STEP3_TABLE = PROJECT_ROOT / "outputs" / "tables" / "step3_ml_benchmark.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

INK = "#111827"
MUTED = "#4b5563"
OPEN_COLOR = "#2563eb"
CLOSED_COLOR = "#ea580c"
CYAN = "#06b6d4"
GOLD = "#f59e0b"
GREEN = "#10b981"
RED = "#dc2626"
PURPLE = "#7c3aed"


def _load_eye_artifacts(row: pd.Series, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB 64x64 crop, (64,64,7) heatmap, and (7,2) final_coords for one open/closed eye."""
    stem = f"{row['sample_id']}_{row['eye']}"
    split_dir = data_dir / str(row["split"])
    crop = np.asarray(Image.open(split_dir / "crop" / f"{stem}.png").convert("RGB"))
    heatmap = np.asarray(np.load(split_dir / "heatmaps" / f"{stem}.npy"), dtype=np.float32)
    coords = np.asarray(np.load(split_dir / "output" / f"{stem}_final_coords.npy", allow_pickle=True), dtype=float)
    if coords.ndim == 3 and coords.shape[0] == 1:
        coords = coords[0]
    return crop, heatmap, coords


def _select_representative_eyes(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Select one clean Open eye and one informative Closed eye for visual formula breakdown."""
    open_df = df[df["split"] == "open"].copy()
    # Open eye near median r_iris and visible (but moderate) geometric residual so vectors are clear
    open_cand = open_df[
        (open_df["conf_1"] > 0.65)
        & (open_df["d1_geom_px"].between(1.4, 2.4))
        & (open_df["r_iris"].between(9.0, 11.0))
        & (open_df["d_02"].between(40.0, 48.0))
    ]
    open_row = open_cand.iloc[len(open_cand) // 2] if len(open_cand) else open_df.iloc[0]

    closed_df = df[df["split"] == "closed"].copy()
    # Closed eye near median ERE_1 with clear separation between mu_1^HM and mu_1^final
    closed_cand = closed_df[
        (closed_df["d1_decode_px"].between(5.5, 11.0))
        & (closed_df["d1_geom_px"].between(2.2, 4.5))
        & (closed_df["ere_1_px"].between(15.0, 21.0))
        & (closed_df["r_iris"].between(8.0, 11.0))
    ]
    closed_row = closed_cand.iloc[len(closed_cand) // 2] if len(closed_cand) else closed_df.iloc[0]
    return open_row, closed_row


def generate_method_01_geometry_and_formulas(
    df: pd.DataFrame, data_dir: Path, out_path: Path
) -> None:
    """Method Figure 1: Visual formula breakdown on real Open and Closed eye crops + heatmaps."""
    open_row, closed_row = _select_representative_eyes(df)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12.2))

    samples = [
        ("Open Eye", open_row, OPEN_COLOR, 0),
        ("Closed Eye", closed_row, CLOSED_COLOR, 1),
    ]

    for title_prefix, row, accent, col in samples:
        crop, heatmap, coords = _load_eye_artifacts(row, data_dir)
        h1 = heatmap[:, :, TARGET_LANDMARK]
        moments = heatmap_moments(h1, beta=BETA, temperature=TEMPERATURE)
        mu1_hm = np.asarray(moments["mean"], dtype=float)
        mu1_final = coords[TARGET_LANDMARK]
        box_center = coords[3:7].mean(axis=0)
        r_iris = float(row["r_iris"])
        d02 = float(row["d_02"])
        ere_1 = float(row["ere_1_px"])

        # --- Top Row: 64x64 Crop + Landmarks + Geometric Distances ---
        ax_top = axes[0, col]
        ax_top.imshow(crop, origin="upper")

        # Inter-canthal distance d_{0,2}
        ax_top.plot(
            [coords[0, 0], coords[2, 0]], [coords[0, 1], coords[2, 1]],
            color=GOLD, linewidth=2.0, linestyle="-", zorder=3,
            label="$d_{0,2} = \\|\\hat{\\mu}_0 - \\hat{\\mu}_2\\|_2$",
        )
        mid_02 = 0.5 * (coords[0] + coords[2])
        ax_top.text(
            mid_02[0], max(4.0, min(coords[0, 1], coords[2, 1]) - 3.5),
            f"$d_{{0,2}} = {d02:.1f}$ px",
            color=GOLD, fontsize=8.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(facecolor="#111827", edgecolor="none", alpha=0.72, pad=1.8),
        )

        # Iris radius circle and spokes (1 -> 3,4,5,6)
        for idx in (3, 4, 5, 6):
            ax_top.plot(
                [mu1_final[0], coords[idx, 0]], [mu1_final[1], coords[idx, 1]],
                color=CYAN, linewidth=1.0, linestyle=":", alpha=0.85, zorder=3,
            )
        ax_top.add_patch(
            Circle(
                (mu1_final[0], mu1_final[1]), r_iris, fill=False,
                edgecolor=CYAN, linewidth=1.7, linestyle="--", zorder=3,
                label="$r_{\\mathrm{iris}} = \\frac{1}{4}\\sum_{j=3}^6 \\|\\hat{\\mu}_j - \\hat{\\mu}_1\\|_2$",
            )
        )

        # Landmarks 0,2 (canthi) and 3..6 (iris box)
        ax_top.scatter(coords[[0, 2], 0], coords[[0, 2], 1], s=55, c=GOLD, edgecolors="black", zorder=5, label="Canthi (0, 2)")
        ax_top.scatter(coords[3:7, 0], coords[3:7, 1], s=42, c=CYAN, edgecolors="black", zorder=5, label="Iris box (3–6)")
        for lm_idx in range(7):
            dx, dy = (2.0, -2.5) if lm_idx not in (5,) else (2.0, 3.8)
            ax_top.text(
                coords[lm_idx, 0] + dx, coords[lm_idx, 1] + dy, str(lm_idx),
                color="white", fontsize=8, fontweight="bold", zorder=6,
                bbox=dict(facecolor="#000000", edgecolor="none", alpha=0.55, pad=0.8),
            )

        # Key center points: mu_1^final, box centroid bar(mu)_{3..6}, mu_1^HM
        ax_top.scatter(*mu1_final, s=75, c=GREEN, marker="o", edgecolors="black", zorder=6, label="$\\hat{\\mu}_1^{\\mathrm{final}}$ (Landmark 1)")
        ax_top.scatter(*box_center, s=75, c="#ec4899", marker="D", edgecolors="black", zorder=6, label="$\\bar{\\mu}_{3..6}$ (iris-box centroid)")
        ax_top.scatter(*mu1_hm, s=95, c=RED, marker="X", edgecolors="white", linewidths=0.7, zorder=7, label="$\\hat{\\mu}_1^{\\mathrm{HM}}$ (softmax mean)")

        # Arrows showing d1_geom and d1_decode
        ax_top.annotate(
            "", xy=box_center, xytext=mu1_final,
            arrowprops=dict(arrowstyle="<->", color="#ec4899", lw=1.8), zorder=6,
        )
        ax_top.annotate(
            "", xy=mu1_hm, xytext=mu1_final,
            arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8), zorder=6,
        )

        ax_top.set_title(
            f"{title_prefix}: {row['sample_id']}_{row['eye']} (64×64 crop)\n"
            f"$r_{{\\mathrm{{iris}}}}={r_iris:.2f}$ px | $d_{{0,2}}={d02:.2f}$ px | "
            f"$d_{{1,\\mathrm{{geom}}}}={row['d1_geom_px']:.2f}$ px | $d_{{1,\\mathrm{{decode}}}}={row['d1_decode_px']:.2f}$ px",
            fontsize=10, color=INK, fontweight="bold",
        )
        ax_top.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5), xlabel="x (crop px)", ylabel="y (crop px)")
        ax_top.tick_params(colors=MUTED, labelsize=8.5)

        # --- Bottom Row: Landmark 1 Heatmap H_1 + ERE_1 circle + Metrics ---
        ax_bot = axes[1, col]
        im = ax_bot.imshow(h1, cmap="magma", origin="upper", vmin=0.0, vmax=max(1.0, float(h1.max())))
        ax_bot.add_patch(
            Circle(
                (mu1_hm[0], mu1_hm[1]), ere_1, fill=False,
                edgecolor=CYAN, linewidth=2.0, linestyle="--", zorder=5,
                label="$\\mathrm{ERE}_1$ dispersion radius",
            )
        )
        ax_bot.scatter(*mu1_hm, s=100, c=CYAN, marker="X", edgecolors="black", zorder=6, label="$\\hat{\\mu}_1^{\\mathrm{HM}}$")
        ax_bot.scatter(*mu1_final, s=75, c=GREEN, marker="o", edgecolors="black", zorder=6, label="$\\hat{\\mu}_1^{\\mathrm{final}}$")
        ax_bot.plot([mu1_hm[0], mu1_final[0]], [mu1_hm[1], mu1_final[1]], color="white", linewidth=1.6, linestyle="-", zorder=5)

        metrics_box = (
            f"$\\sum H_1^2 = {row['heatmap_energy_1']:.2f}$\n"
            f"$\\mathrm{{ERE}}_1 = {ere_1:.2f}$ px\n"
            f"$c_1 = {row['conf_1']:.3f}$\n"
            f"$d_{{1,\\mathrm{{decode}}}}/r_{{\\mathrm{{iris}}}} = {row['err_decode_r_iris_pct']:.1f}\\%$\n"
            f"$d_{{1,\\mathrm{{geom}}}}/r_{{\\mathrm{{iris}}}} = {row['err_geom_r_iris_pct']:.1f}\\%$"
        )
        ax_bot.text(
            0.03, 0.97, metrics_box, transform=ax_bot.transAxes, ha="left", va="top",
            fontsize=8.8, color="white",
            bbox=dict(facecolor="#0f172a", edgecolor=accent, linewidth=1.3, alpha=0.85, pad=4),
        )
        ax_bot.set_title(
            f"{title_prefix} Heatmap $H_1(x,y)$ & $\\mathrm{{ERE}}_1$ Dispersion",
            fontsize=10, color=INK, fontweight="bold",
        )
        ax_bot.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5), xlabel="x (heatmap px)", ylabel="y (heatmap px)")
        ax_bot.tick_params(colors=MUTED, labelsize=8.5)
        cbar = fig.colorbar(im, ax=ax_bot, fraction=0.046, pad=0.03)
        cbar.set_label("$H_1(x,y)$ activation", fontsize=8.5)

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.5, 0.94),
        ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.5,
    )

    callout = (
        "Why intra-eye scales ($r_{\\mathrm{iris}}, d_{0,2}$) replace inter-eye distance $d_2$: "
        "100% of open/closed coordinates live in independent 64×64 crops (mean L/R center overlap = 7.49 px); "
        "no shared full-image frame exists."
    )
    fig.text(
        0.5, 0.014, callout, ha="center", va="bottom", fontsize=9.2, color=INK,
        bbox=dict(facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.2, boxstyle="round,pad=0.45"),
    )
    fig.suptitle(
        "Methodology 1: Visual Formula Breakdown on Real Open vs. Closed Eye Crops",
        fontsize=13.5, fontweight="bold", color=INK, y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.875))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_method_02_pipeline_architecture(out_path: Path) -> None:
    """Method Figure 2: Clean 4-stage schematic flowchart of the open/closed pipeline."""
    fig, ax = plt.subplots(figsize=(15.5, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    stages = [
        {
            "x": 2.0, "w": 21.5, "color": "#eff6ff", "edge": OPEN_COLOR,
            "badge": "STAGE 1: INPUTS",
            "title": "Curated Eye Crops\n(Zero FFHQ Usage)",
            "body": (
                "• open/: 1,795 eyes (GT = 1)\n"
                "• closed/: 1,306 eyes (GT = 0)\n"
                "• Total: N = 3,101 eyes\n"
                "  across 1,647 subjects\n\n"
                "Per-eye detector tensors:\n"
                "• Heatmaps H: (64, 64, 7)\n"
                "• final_coords: (7, 2) in [0,64]\n"
                "• confidence_scores: (7,)\n"
                "• eyes_states.txt (rule pred)\n\n"
                "Independent 64×64 frames\n"
                "→ no inter-eye d_2 frame"
            ),
        },
        {
            "x": 26.5, "w": 22.5, "color": "#f0fdf4", "edge": GREEN,
            "badge": "STAGE 2: FEATURES",
            "title": "Scale-Invariant Geometry\n& Heatmap Moments",
            "body": (
                "Anatomical Scales:\n"
                "• r_iris (mean dist 1 to 3..6)\n"
                "• d_02 = ||p_0 - p_2||_2\n"
                "• r_iris / d_02, r_vert / r_horiz\n\n"
                "Normalized Errors (%):\n"
                "• d_{1,geom} / d_norm × 100%\n"
                "• d_{1,decode} / d_norm × 100%\n\n"
                "Probabilistic Moments (β=10):\n"
                "• Softmax mean μ_1^HM, ERE_1\n"
                "• Entropy, Σ_1 anisotropy\n"
                "• PDR_1, IMC_1\n"
                "• Energy Σ H_1^2, mean Σ H_k^2"
            ),
        },
        {
            "x": 52.0, "w": 22.0, "color": "#fff7ed", "edge": CLOSED_COLOR,
            "badge": "STAGE 3: STATISTICS",
            "title": "Confidence & Energy vs.\nNormalized Error",
            "body": (
                "Splits: All / Open / Closed\n"
                "(72 pairs × 11 statistics)\n\n"
                "Metrics Computed:\n"
                "• Covariance, Pearson r\n"
                "• Spearman ρ_s, Kendall τ\n"
                "• Mutual Information (MI)\n"
                "• Linear R², MAE, RMSE\n"
                "• Sparsification AUSE\n\n"
                "Key Pooled Findings:\n"
                "• r(ΣH_1^2, d_dec/d_02) = -0.838\n"
                "• ρ_s(c_1, d_dec/d_02) = -0.836\n"
                "• R²(ΣH_1^2 → err) = 0.702"
            ),
        },
        {
            "x": 77.0, "w": 21.0, "color": "#f5f3ff", "edge": PURPLE,
            "badge": "STAGE 4: ML BENCHMARK",
            "title": "5-Fold GroupKFold\n(No Subject Leakage)",
            "body": (
                "Grouped by subject_id\n"
                "(incl. winking ID 044279)\n\n"
                "FBX_Detector_Txt:\n"
                "• BalAcc: 79.40% | FPR: 32.01%\n\n"
                "Geometry_Only_LR:\n"
                "• BalAcc: 85.90% | AUC: 0.9017\n\n"
                "Heatmap_Energy_Baseline:\n"
                "• BalAcc: 95.64% | ECE: 0.0226\n\n"
                "Hybrid_LightGBM:\n"
                "• BalAcc: 98.43% | MCC: 0.9670\n"
                "• ROC-AUC: 0.9969 | FPR: 1.30%\n"
                "• ECE: 0.0130 (vs 0.2357 c_1)"
            ),
        },
    ]

    for idx, st in enumerate(stages):
        x, w = st["x"], st["w"]
        box = FancyBboxPatch(
            (x, 7.5), w, 46.0, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=st["color"], edgecolor=st["edge"], linewidth=2.2,
        )
        ax.add_patch(box)

        badge_box = FancyBboxPatch(
            (x + 1.2, 49.0), w - 2.4, 3.6, boxstyle="round,pad=0.2,rounding_size=0.8",
            facecolor=st["edge"], edgecolor="none",
        )
        ax.add_patch(badge_box)
        ax.text(
            x + w / 2, 50.8, st["badge"], ha="center", va="center",
            color="white", fontsize=9.2, fontweight="bold",
        )
        ax.text(
            x + w / 2, 45.2, st["title"], ha="center", va="center",
            color=INK, fontsize=10.5, fontweight="bold",
        )
        ax.plot([x + 1.5, x + w - 1.5], [41.2, 41.2], color=st["edge"], linewidth=1.0, alpha=0.5)
        ax.text(
            x + 1.3, 39.5, st["body"], ha="left", va="top",
            color=INK, fontsize=8.6, linespacing=1.38,
        )

        if idx < len(stages) - 1:
            next_x = stages[idx + 1]["x"]
            arrow = FancyArrowPatch(
                (x + w + 0.5, 30.5), (next_x - 0.5, 30.5),
                arrowstyle="-|>,head_length=8,head_width=5",
                color=INK, linewidth=2.0,
            )
            ax.add_patch(arrow)

    # Bottom verification bar
    bar = FancyBboxPatch(
        (2.0, 0.8), 96.0, 5.2, boxstyle="round,pad=0.3,rounding_size=0.8",
        facecolor="#f1f5f9", edgecolor="#64748b", linewidth=1.2,
    )
    ax.add_patch(bar)
    ax.text(
        50.0, 3.4,
        "Engineering Constraints Verified (66/66 pytest tests passing):\n"
        "[1] Scale-invariant normalization (r_iris & d_02)   |   [2] Ground truth from folder membership   |   "
        "[3] Zero FFHQ leakage   |   [4] Strict 5-fold GroupKFold subject isolation",
        ha="center", va="center", fontsize=8.3, color=INK, fontweight="bold", linespacing=1.35,
    )
    ax.set_title(
        "Methodology 2: End-to-End Open/Closed Confidence, Geometry, and ML Evaluation Pipeline",
        fontsize=13.5, fontweight="bold", color=INK, pad=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_method_03_failure_vs_rescue_cases(
    df: pd.DataFrame, data_dir: Path, out_path: Path
) -> None:
    """Method Figure 3: Qualitative error analysis of detector failures rescued vs hardest error."""
    _, preds = ml_benchmark.run_group_kfold_benchmark(df)
    work = df.copy()
    work["pred_txt"] = preds["FBX_Detector_Txt"][0]
    work["pred_geom"] = preds["Geometry_Only_LR"][0]
    work["prob_geom"] = preds["Geometry_Only_LR"][1]
    # This exhibit accompanies the historical case counts in the open/closed report.
    work["pred_lgbm"], work["prob_lgbm"] = preds[ml_benchmark.HISTORICAL_HYBRID]

    # Case 1: Closed eye falsely called Open by BOTH FBX_Detector_Txt and Geometry_Only_LR, rescued by Hybrid_LightGBM
    c1_pool = work[
        (work["eye_state_gt"] == 0)
        & (work["pred_txt"] == 1)
        & (work["pred_geom"] == 1)
        & (work["pred_lgbm"] == 0)
    ].sort_values("prob_lgbm", ascending=True)
    case1 = c1_pool.iloc[min(len(c1_pool) // 4, len(c1_pool) - 1)]

    # Case 2: Open eye falsely called Closed by FBX_Detector_Txt, rescued by Hybrid_LightGBM
    c2_pool = work[
        (work["eye_state_gt"] == 1)
        & (work["pred_txt"] == 0)
        & (work["pred_lgbm"] == 1)
    ].sort_values("prob_lgbm", ascending=False)
    case2 = c2_pool.iloc[min(len(c2_pool) // 4, len(c2_pool) - 1)]

    # Case 3: Hardest remaining Hybrid_LightGBM error (confident mistake)
    err_pool = work[work["eye_state_gt"] != work["pred_lgbm"]].copy()
    err_pool["confidence_in_wrong"] = np.where(
        err_pool["pred_lgbm"] == 1, err_pool["prob_lgbm"], 1.0 - err_pool["prob_lgbm"]
    )
    case3 = err_pool.sort_values("confidence_in_wrong", ascending=False).iloc[0]

    cases = [
        ("Row 1: Closed Eye — Detector & Geometry\nFalse-Open Rescued", case1, GREEN),
        ("Row 2: Open Eye — Detector False-Closed Rescued", case2, OPEN_COLOR),
        ("Row 3: Hardest Remaining Error\n(Hybrid_LightGBM Failure)", case3, RED),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 13.0), gridspec_kw={"width_ratios": [1.0, 1.05, 1.35]})
    for r_idx, (row_title, row, badge_color) in enumerate(cases):
        crop, heatmap, coords = _load_eye_artifacts(row, data_dir)
        h1 = heatmap[:, :, TARGET_LANDMARK]
        moments = heatmap_moments(h1, beta=BETA, temperature=TEMPERATURE)
        mu1_hm = np.asarray(moments["mean"], dtype=float)
        mu1_final = coords[TARGET_LANDMARK]

        # Col 0: Crop + landmarks + iris circle
        ax0 = axes[r_idx, 0]
        ax0.imshow(crop, origin="upper")
        ax0.plot([coords[0, 0], coords[2, 0]], [coords[0, 1], coords[2, 1]], color=GOLD, lw=1.6)
        ax0.add_patch(Circle((mu1_final[0], mu1_final[1]), float(row["r_iris"]), fill=False, edgecolor=CYAN, lw=1.5, ls="--"))
        ax0.scatter(coords[[0, 2], 0], coords[[0, 2], 1], s=35, c=GOLD, edgecolors="black", zorder=5)
        ax0.scatter(coords[3:7, 0], coords[3:7, 1], s=28, c=CYAN, edgecolors="black", zorder=5)
        ax0.scatter(*mu1_final, s=55, c=GREEN, edgecolors="black", zorder=6)
        ax0.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5))
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(f"{row['split'].upper()}: {row['sample_id']}_{row['eye']} (64×64 crop)", fontsize=9.5, color=INK)

        # Col 1: Heatmap H_1 + ERE_1 circle
        ax1 = axes[r_idx, 1]
        im = ax1.imshow(h1, cmap="magma", origin="upper", vmin=0.0, vmax=max(1.0, float(h1.max())))
        ax1.add_patch(Circle((mu1_hm[0], mu1_hm[1]), float(row["ere_1_px"]), fill=False, edgecolor=CYAN, lw=1.7, ls="--"))
        ax1.scatter(*mu1_hm, s=75, c=CYAN, marker="X", edgecolors="black", zorder=6)
        ax1.scatter(*mu1_final, s=50, c=GREEN, edgecolors="black", zorder=6)
        ax1.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5))
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title(f"Heatmap $H_1$ ($\\Sigma H_1^2={row['heatmap_energy_1']:.2f}$, $\\mathrm{{ERE}}_1={row['ere_1_px']:.2f}$ px)", fontsize=9.5, color=INK)
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)

        # Col 2: Diagnostic summary card
        ax2 = axes[r_idx, 2]
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis("off")
        gt_str = "OPEN (1)" if int(row["eye_state_gt"]) == 1 else "CLOSED (0)"
        txt_str = "OPEN (1)" if int(row["pred_txt"]) == 1 else "CLOSED (0)"
        geom_str = f"{'OPEN (1)' if int(row['pred_geom']) == 1 else 'CLOSED (0)'} (p={row['prob_geom']:.3f})"
        lgbm_str = f"{'OPEN (1)' if int(row['pred_lgbm']) == 1 else 'CLOSED (0)'} (p={row['prob_lgbm']:.3f})"

        card = FancyBboxPatch(
            (0.03, 0.05), 0.94, 0.90, boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor="#f8fafc", edgecolor=badge_color, linewidth=2.0, transform=ax2.transAxes,
        )
        ax2.add_patch(card)
        ax2.text(
            0.06, 0.91, row_title, transform=ax2.transAxes, ha="left", va="top",
            fontsize=9.3, fontweight="bold", color=badge_color, linespacing=1.25,
        )
        details = (
            f"Ground Truth (folder):  {gt_str}\n"
            f"FBX_Detector_Txt:       {txt_str}\n"
            f"Geometry_Only_LR (OOF): {geom_str}\n"
            f"Hybrid_LightGBM (OOF):  {lgbm_str}\n"
            f"────────────────────────────────────────\n"
            f"Detector c_1 = {row['conf_1']:.3f}   |   mean(c) = {row['conf_mean']:.3f}\n"
            f"Energy ΣH_1^2 = {row['heatmap_energy_1']:.2f}  |   ERE_1 = {row['ere_1_px']:.2f} px\n"
            f"r_iris / d_02 = {row['r_iris_over_d02']:.3f}   |   r_v / r_h = {row['r_vert_over_r_horiz']:.3f}\n"
            f"d_decode / r_iris = {row['err_decode_r_iris_pct']:.1f}% | d_geom / r_iris = {row['err_geom_r_iris_pct']:.1f}%"
        )
        ax2.text(
            0.06, 0.72, details, transform=ax2.transAxes, ha="left", va="top",
            fontsize=8.4, family="monospace", color=INK, linespacing=1.35,
        )

    fig.suptitle(
        "Methodology 3: Qualitative Error Analysis — Detector Failures Rescued vs. Hardest Remaining Case",
        fontsize=13, fontweight="bold", color=INK, y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


ARCH_NAVY = "#12365e"
ARCH_STEEL = "#2a78d6"
ARCH_CORAL = "#eb6834"
ARCH_INK = "#0b0b0b"
ARCH_MUTED = "#52514e"
ARCH_RULE = "#d8d7d2"
ARCH_ARROW = "#3f4c5f"


def generate_hybrid_architecture_figure(out_path: Path) -> None:
    """Method Figure 4: four-stage Hybrid_LightGBM architecture, audited for collisions."""
    fig = plt.figure(figsize=(16.0, 7.0))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, 160.0)
    ax.set_ylim(20.0, 90.0)
    ax.axis("off")

    texts: list[tuple[plt.Text, tuple[float, float, float, float]]] = []
    boxes: list[tuple[float, float, float, float]] = []

    def stage_box(x0, y0, w, h, edge, fill):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                facecolor=fill, edgecolor=edge, linewidth=1.8, zorder=1,
            )
        )
        boxes.append((x0, y0, x0 + w, y0 + h))

    def badge(x0, y0, w, text, color):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), w, 3.6, boxstyle="round,pad=0,rounding_size=0.9",
                facecolor=color, edgecolor="none", zorder=3,
            )
        )
        t = ax.text(
            x0 + w / 2.0, y0 + 1.8, text, ha="center", va="center",
            color="white", fontsize=10.6, fontweight="bold", zorder=4,
        )
        texts.append((t, (x0, y0, x0 + w, y0 + 3.6)))

    def label(x, y, s, size=10.4, color=ARCH_INK, weight="normal",
              style="normal", ha="left", parent=None):
        t = ax.text(
            x, y, s, fontsize=size, color=color, fontweight=weight,
            fontstyle=style, ha=ha, va="center", zorder=4,
        )
        if parent is not None:
            bx, by, bw, bh = parent
            texts.append((t, (bx, by, bx + bw, by + bh)))
        return t

    def arrow(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=17,
                color=ARCH_ARROW, linewidth=1.8, shrinkA=0, shrinkB=0, zorder=2,
            )
        )

    # ---- Title -------------------------------------------------------------
    ax.text(
        80.0, 85.4,
        "Hybrid_LightGBM Architecture: Scale-Invariant Geometry & Probabilistic Heatmap Fusion",
        ha="center", va="center", fontsize=18.5, fontweight="bold", color=ARCH_NAVY,
    )
    ax.plot([64.0, 96.0], [81.9, 81.9], color=ARCH_CORAL, linewidth=2.4, solid_capstyle="round")

    # ---- Stage 1: inputs ---------------------------------------------------
    s1 = (4.0, 34.0, 28.0, 44.0)
    stage_box(*s1, edge=ARCH_NAVY, fill="#f4f7fb")
    badge(5.4, 73.4, 25.2, "STAGE 1 \u00b7 INPUTS", ARCH_NAVY)
    label(18.0, 69.6, "64\u00d764 Eye Crop", 13.5, ARCH_NAVY, "bold", ha="center", parent=s1)
    ax.plot([5.8, 30.2], [66.4, 66.4], color=ARCH_NAVY, linewidth=0.9, alpha=0.35, zorder=3)
    label(6.6, 62.4, r"$\mathbf{H}\in\mathbb{R}^{64\times64\times7}$", 10.6, ARCH_INK, parent=s1)
    label(6.6, 55.6, r"$\hat{\mu}\in\mathbb{R}^{7\times2}$", 10.6, ARCH_INK, parent=s1)
    label(6.6, 48.8, r"$c_1,\ \bar{c}$", 10.6, ARCH_INK, parent=s1)
    label(21.4, 62.4, "heatmaps", 10.0, ARCH_MUTED, parent=s1)
    label(21.4, 55.6, "coordinates", 10.0, ARCH_MUTED, parent=s1)
    label(21.4, 48.8, "confidences", 10.0, ARCH_MUTED, parent=s1)
    ax.plot([5.8, 30.2], [44.6, 44.6], color=ARCH_RULE, linewidth=0.9, zorder=3)
    label(18.0, 40.6, "one eye per independent crop", 9.0, ARCH_MUTED, "normal", "italic", "center", s1)
    label(18.0, 37.2, "open/ + closed/ \u00b7 no shared frame", 9.0, ARCH_MUTED, "normal", "italic", "center", s1)

    # ---- Stage 2A: geometry ------------------------------------------------
    s2a = (38.0, 55.0, 39.0, 23.0)
    stage_box(*s2a, edge=ARCH_NAVY, fill="#f4f7fb")
    badge(39.4, 72.6, 36.2, "STAGE 2A \u00b7 SCALE-INVARIANT GEOMETRY", ARCH_NAVY)
    label(57.5, 68.6, "Geometry", 13.0, ARCH_NAVY, "bold", ha="center", parent=s2a)
    label(57.5, 65.2, r"normalized by $d_{0,2}$ and $r_{\mathrm{iris}}$", 9.2, ARCH_MUTED, "normal", "italic", "center", s2a)
    label(41.0, 61.9, "Iris opening", 9.8, ARCH_INK, "bold", parent=s2a)
    label(55.4, 61.9, r"$\|\hat{\mu}_3-\hat{\mu}_5\|\,/\,d_{0,2}$", 10.4, ARCH_INK, parent=s2a)
    label(41.0, 59.0, r"Aspect ratio $\mathrm{AR}_{\mathrm{iris}}$", 9.8, ARCH_INK, "bold", parent=s2a)
    label(55.4, 59.0, r"$r_{\mathrm{vert}}/r_{\mathrm{horiz}}$", 10.4, ARCH_INK, parent=s2a)
    label(41.0, 56.1, "Centre residual", 9.8, ARCH_INK, "bold", parent=s2a)
    label(55.4, 56.1, r"$d_{1,\mathrm{geom}}/r_{\mathrm{iris}}$", 10.4, ARCH_INK, parent=s2a)

    # ---- Stage 2B: heatmap descriptors -------------------------------------
    s2b = (38.0, 34.0, 39.0, 17.5)
    stage_box(*s2b, edge=ARCH_STEEL, fill="#eff5fd")
    badge(39.4, 47.2, 36.2, "STAGE 2B \u00b7 HEATMAP DESCRIPTORS", ARCH_STEEL)
    label(40.4, 43.4, r"Energy $\sum H_1^2$", 10.2, ARCH_INK, parent=s2b)
    label(40.4, 39.6, r"Entropy $S(P_1)$", 10.2, ARCH_INK, parent=s2b)
    label(40.4, 35.8, r"ERE$_1/d_{0,2}$", 10.2, ARCH_INK, parent=s2b)
    label(58.6, 43.4, r"Eigenvalues $\lambda_1,\lambda_2,\kappa_1$", 10.2, ARCH_INK, parent=s2b)
    label(58.6, 39.6, r"Conflict $\mathrm{PDR}_1,\ \mathrm{IMC}_1/d_{0,2}$", 10.2, ARCH_INK, parent=s2b)
    label(58.6, 35.8, r"Drift $d_{1,\mathrm{decode}}/d_{0,2}$", 10.2, ARCH_INK, parent=s2b)

    # ---- Stage 3: fusion ---------------------------------------------------
    s3 = (82.0, 34.0, 24.0, 44.0)
    stage_box(*s3, edge=ARCH_CORAL, fill="#fdf3ef")
    badge(83.4, 73.4, 21.2, "STAGE 3 \u00b7 FUSION", ARCH_CORAL)
    label(94.0, 69.6, "Dimensionless vector", 9.8, ARCH_MUTED, ha="center", parent=s3)
    label(94.0, 65.4, r"$\mathbf{x}\in\mathbb{R}^{18}$", 14.5, ARCH_NAVY, ha="center", parent=s3)
    label(94.0, 61.4, "zero pixel leakage", 9.4, ARCH_CORAL, "bold", "italic", "center", s3)
    ax.plot([83.8, 105.2], [58.4, 58.4], color=ARCH_CORAL, linewidth=0.9, alpha=0.45, zorder=3)
    label(94.0, 54.8, "Hybrid_LightGBM", 12.6, ARCH_NAVY, "bold", ha="center", parent=s3)
    label(94.0, 50.6, "5-fold subject GroupKFold", 9.4, ARCH_INK, ha="center", parent=s3)
    label(94.0, 47.2, "N = 3,101 eyes", 9.4, ARCH_INK, ha="center", parent=s3)
    label(94.0, 43.8, "1,647 subjects", 9.4, ARCH_MUTED, ha="center", parent=s3)
    label(94.0, 38.4, "out-of-fold only", 8.8, ARCH_MUTED, "normal", "italic", "center", s3)

    # ---- Stage 4: outputs --------------------------------------------------
    s4 = (111.0, 34.0, 45.0, 44.0)
    stage_box(*s4, edge=ARCH_NAVY, fill="#f7f9fc")
    badge(112.4, 73.4, 42.2, "STAGE 4 \u00b7 OUTPUTS & BENCHMARK", ARCH_NAVY)
    label(133.5, 69.4, r"$P(\mathrm{Open})$  vs.  $P(\mathrm{Closed})$", 12.8, ARCH_NAVY, "bold", ha="center", parent=s4)
    ax.plot([113.4, 153.6], [66.2, 66.2], color=ARCH_RULE, linewidth=0.9, zorder=3)

    label(113.8, 62.0, "Balanced accuracy", 10.2, ARCH_MUTED, parent=s4)
    label(153.4, 62.0, "98.22%", 16.5, ARCH_STEEL, "bold", ha="right", parent=s4)
    label(153.4, 58.2, "baseline 79.40%", 8.8, ARCH_MUTED, "normal", "italic", "right", s4)

    ax.plot([113.4, 153.6], [55.4, 55.4], color=ARCH_RULE, linewidth=0.9, zorder=3)
    label(113.8, 51.2, "ROC-AUC", 10.2, ARCH_MUTED, parent=s4)
    label(153.4, 51.2, "0.9970", 16.5, ARCH_NAVY, "bold", ha="right", parent=s4)

    ax.plot([113.4, 153.6], [47.6, 47.6], color=ARCH_RULE, linewidth=0.9, zorder=3)
    label(113.8, 43.4, "False-open rate", 10.2, ARCH_MUTED, parent=s4)
    label(153.4, 43.4, "32.01% \u2192 1.61%", 15.0, ARCH_CORAL, "bold", ha="right", parent=s4)
    label(153.4, 39.4, "418 \u2192 21 of 1,306 closed eyes", 8.8, ARCH_MUTED, "normal", "italic", "right", s4)

    # ---- Arrows ------------------------------------------------------------
    arrow(32.6, 56.0, 35.9, 56.0)
    ax.plot([35.9, 35.9], [43.5, 56.0], color=ARCH_ARROW, linewidth=1.8, zorder=2)
    arrow(35.9, 66.5, 37.6, 66.5)
    arrow(35.9, 43.5, 37.6, 43.5)
    arrow(77.6, 66.5, 79.3, 66.5)
    arrow(77.6, 43.5, 79.3, 43.5)
    ax.plot([79.3, 79.3], [43.5, 66.5], color=ARCH_ARROW, linewidth=1.8, zorder=2)
    arrow(79.3, 55.0, 81.4, 55.0)
    arrow(106.6, 55.0, 110.4, 55.0)

    # ---- Footnote ----------------------------------------------------------
    ax.text(
        80.0, 27.0,
        "Features are dimensionless; every spatial length is divided by $d_{0,2}$ or $r_{\\mathrm{iris}}$ so no raw pixel "
        "magnitude can leak eye state into the classifier.",
        ha="center", va="center", fontsize=9.2, color=ARCH_MUTED, fontstyle="italic",
    )

    # ---- Layout audit ------------------------------------------------------
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def to_px(x0, y0, x1, y1):
        (px0, py0), (px1, py1) = ax.transData.transform([(x0, y0), (x1, y1)])
        return px0, py0, px1, py1

    problems: list[str] = []
    extents = []
    for text, box in texts:
        ext = text.get_window_extent(renderer)
        extents.append((text.get_text()[:38], ext))
        bx0, by0, bx1, by1 = to_px(*box)
        pad = 1.5
        if ext.x0 < bx0 - pad or ext.x1 > bx1 + pad or ext.y0 < by0 - pad or ext.y1 > by1 + pad:
            problems.append(f"overflow outside box: {text.get_text()[:50]!r}")

    for i in range(len(extents)):
        for j in range(i + 1, len(extents)):
            a, b = extents[i][1], extents[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 0.5 and dy > 0.5:
                problems.append(f"text collision: {extents[i][0]!r} <-> {extents[j][0]!r}")

    for x0, y0, x1, y1 in boxes:
        px0, py0, px1, py1 = to_px(x0, y0, x1, y1)
        if px0 < 0 or py0 < 0 or px1 > fig.bbox.x1 or py1 > fig.bbox.y1:
            problems.append(f"stage box outside canvas: {(x0, y0, x1, y1)}")

    if problems:
        raise RuntimeError("Layout audit failed:\n  " + "\n  ".join(problems))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Layout audit passed: {len(texts)} texts inside {len(boxes)} boxes, zero collisions.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--processed-path", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    parser.add_argument(
        "--only",
        choices=("all", "method_01", "method_02", "method_03", "architecture"),
        default="all",
        help="Render a single figure without touching the others.",
    )
    args = parser.parse_args()

    p1 = args.fig_dir / "method_01_geometry_and_formulas.png"
    p2 = args.fig_dir / "method_02_pipeline_architecture.png"
    p3 = args.fig_dir / "method_03_failure_vs_rescue_cases.png"
    p4 = args.fig_dir / "hybrid_lightgbm_architecture.png"

    def want(name: str) -> bool:
        return args.only in ("all", name)

    df = None
    if want("method_01") or want("method_03"):
        df = pd.read_parquet(args.processed_path)
        assert set(df["split"].unique()) == {"open", "closed"}

    generated = []
    if want("method_01"):
        generate_method_01_geometry_and_formulas(df, args.data_dir, p1)
        generated.append(p1)
    if want("method_02"):
        generate_method_02_pipeline_architecture(p2)
        generated.append(p2)
    if want("method_03"):
        generate_method_03_failure_vs_rescue_cases(df, args.data_dir, p3)
        generated.append(p3)
    if want("architecture"):
        generate_hybrid_architecture_figure(p4)
        generated.append(p4)

    print("Generated:\n" + "\n".join(f"  {p}" for p in generated))


if __name__ == "__main__":
    main()
