"""Step 2: Confidence vs. error correlation, covariance, and distribution analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "open_closed_features.parquet"
TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "step2_correlation_covariance.csv"
FIG_SCATTER_PATH = PROJECT_ROOT / "outputs" / "figures" / "step2_confidence_vs_error.png"
FIG_MATRIX_PATH = PROJECT_ROOT / "outputs" / "figures" / "step2_covariance_correlation_heatmap.png"

SIGNALS = [
    "conf_1",
    "conf_mean",
    "heatmap_energy_1",
    "heatmap_energy_mean",
]

ERROR_METRICS = [
    "err_decode_r_iris_pct",
    "err_decode_d02_pct",
    "err_geom_r_iris_pct",
    "err_geom_d02_pct",
    "err_ere_r_iris_pct",
    "err_ere_d02_pct",
]

MATRIX_COLS = [
    "conf_1",
    "conf_mean",
    "heatmap_energy_1",
    "ere_1_px",
    "r_iris",
    "d_02",
    "err_decode_r_iris_pct",
    "err_decode_d02_pct",
    "err_geom_r_iris_pct",
    "err_geom_d02_pct",
]

MATRIX_LABELS = [
    "conf_1",
    "conf_mean",
    "E(H_1)",
    "ERE_1",
    "r_iris",
    "d_02",
    "d1_dec/r (%)",
    "d1_dec/d02 (%)",
    "d1_geom/r (%)",
    "d1_geom/d02 (%)",
]

SPLIT_COLORS = {"open": "#2a78d6", "closed": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def ause_metric(signal: np.ndarray, errors: np.ndarray) -> float:
    """Area between signal-ranked (descending) and oracle sparsification risk curves."""
    order = np.argsort(-signal)
    counts = np.arange(1, len(errors) + 1)
    risk = np.cumsum(errors[order]) / counts
    oracle = np.cumsum(np.sort(errors)) / counts
    return float(np.mean(risk - oracle))


def compute_pair_stats(
    df: pd.DataFrame, split_name: str, signal_col: str, error_col: str, seed: int = 42
) -> dict[str, object]:
    """Compute covariance, correlations, MI, linear fit metrics, and AUSE for one pair."""
    x = df[signal_col].to_numpy(dtype=float)
    y = df[error_col].to_numpy(dtype=float)

    cov = float(np.cov(x, y, ddof=1)[0, 1])
    pearson_res = pearsonr(x, y)
    spearman_res = spearmanr(x, y)
    kendall_res = kendalltau(x, y)
    mi = float(mutual_info_regression(x.reshape(-1, 1), y, random_state=seed)[0])

    reg = LinearRegression().fit(x.reshape(-1, 1), y)
    y_pred = reg.predict(x.reshape(-1, 1))

    return {
        "split": split_name,
        "signal": signal_col,
        "error_metric": error_col,
        "n": int(len(x)),
        "covariance": cov,
        "pearson_r": float(pearson_res.statistic),
        "pearson_p": float(pearson_res.pvalue),
        "spearman_rho": float(spearman_res.statistic),
        "spearman_p": float(spearman_res.pvalue),
        "kendall_tau": float(kendall_res.statistic),
        "kendall_p": float(kendall_res.pvalue),
        "mutual_info": mi,
        "r2_linear": float(r2_score(y, y_pred)),
        "mae_linear": float(mean_absolute_error(y, y_pred)),
        "rmse_linear": float(root_mean_squared_error(y, y_pred)),
        "ause": ause_metric(x, y),
    }


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_confidence_vs_error(df: pd.DataFrame, metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Confidence / Energy (y-axis) vs Normalized Error % (x-axis), colored by open vs closed."""
    panels = [
        ("conf_1", "err_decode_r_iris_pct", "Confidence $c_1$", "Decode error $d_{1,\\mathrm{decode}}/r_{\\mathrm{iris}}$ (%)"),
        ("conf_1", "err_decode_d02_pct", "Confidence $c_1$", "Decode error $d_{1,\\mathrm{decode}}/d_{0,2}$ (%)"),
        ("conf_1", "err_geom_r_iris_pct", "Confidence $c_1$", "Geometric error $d_{1,\\mathrm{geom}}/r_{\\mathrm{iris}}$ (%)"),
        ("heatmap_energy_1", "err_decode_r_iris_pct", "Heatmap energy $\\sum H_1^2$", "Decode error $d_{1,\\mathrm{decode}}/r_{\\mathrm{iris}}$ (%)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, (y_col, x_col, y_label, x_label) in zip(axes.ravel(), panels):
        for split_name in ("open", "closed"):
            sub = df[df["split"] == split_name]
            x_vals = sub[x_col].to_numpy(dtype=float)
            y_vals = sub[y_col].to_numpy(dtype=float)
            ax.scatter(
                x_vals, y_vals, s=10, alpha=0.35, linewidths=0,
                color=SPLIT_COLORS[split_name], label=f"{split_name} (n={len(sub):,})",
            )
            # Trendline within split (x = normalized error %, y = confidence/energy)
            reg = LinearRegression().fit(x_vals.reshape(-1, 1), y_vals)
            xs = np.linspace(np.percentile(x_vals, 1), np.percentile(x_vals, 99), 100)
            ax.plot(xs, reg.predict(xs.reshape(-1, 1)), color=SPLIT_COLORS[split_name], linewidth=2.0)

        # Pooled trendline
        x_all = df[x_col].to_numpy(dtype=float)
        y_all = df[y_col].to_numpy(dtype=float)
        reg_all = LinearRegression().fit(x_all.reshape(-1, 1), y_all)
        xs_all = np.linspace(0.0, np.percentile(x_all, 99), 120)
        ax.plot(xs_all, reg_all.predict(xs_all.reshape(-1, 1)), color=INK, linestyle="--", linewidth=1.8, label="pooled fit")

        row_all = metrics_df[
            (metrics_df["split"] == "all")
            & (metrics_df["signal"] == y_col)
            & (metrics_df["error_metric"] == x_col)
        ].iloc[0]
        row_open = metrics_df[
            (metrics_df["split"] == "open")
            & (metrics_df["signal"] == y_col)
            & (metrics_df["error_metric"] == x_col)
        ].iloc[0]
        row_closed = metrics_df[
            (metrics_df["split"] == "closed")
            & (metrics_df["signal"] == y_col)
            & (metrics_df["error_metric"] == x_col)
        ].iloc[0]

        stats_txt = (
            f"Pooled: r={row_all['pearson_r']:.3f}, $\\rho_s$={row_all['spearman_rho']:.3f}, $R^2$={row_all['r2_linear']:.3f}\n"
            f"Open:   r={row_open['pearson_r']:.3f}, $\\rho_s$={row_open['spearman_rho']:.3f}\n"
            f"Closed: r={row_closed['pearson_r']:.3f}, $\\rho_s$={row_closed['spearman_rho']:.3f}"
        )
        ax.text(
            0.97, 0.97, stats_txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, color=INK,
            bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9, pad=3),
        )
        ax.set(
            xlabel=x_label,
            ylabel=y_label,
            xlim=(0, np.percentile(x_all, 99.5) * 1.05),
            ylim=(-0.02, 0.85) if y_col == "conf_1" else (-0.5, 31.0),
        )
        _style(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=3, frameon=False, fontsize=9.5, markerscale=2.2,
    )
    fig.suptitle(
        "Step 2: Confidence & Heatmap Energy vs. Scale-Normalized Error (open/ vs. closed/)",
        fontsize=12.5, color=INK, y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _draw_matrix(
    ax: plt.Axes, matrix: np.ndarray, labels: list[str], title: str,
    cmap: str, vmin: float | None = None, vmax: float | None = None, fmt: str = ".2f",
) -> None:
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
    ax.set_title(title, fontsize=10.5, color=INK)
    norm_abs = np.max(np.abs(matrix)) if vmin is None else max(abs(vmin or 0.0), abs(vmax or 0.0))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text = f"{val:{fmt}}" if abs(val) < 100 else f"{val:.0f}"
            color = "white" if abs(val) > 0.55 * (norm_abs + 1e-12) else INK
            ax.text(j, i, text, ha="center", va="center", fontsize=6.5, color=color)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_matrices(df: pd.DataFrame, out_path: Path) -> None:
    """Plot annotated correlation and covariance matrices (pooled + open/closed split)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0))

    corr_all = df[MATRIX_COLS].corr(method="pearson").to_numpy()
    cov_all = df[MATRIX_COLS].cov().to_numpy()
    corr_open = df[df["split"] == "open"][MATRIX_COLS].corr(method="pearson").to_numpy()
    corr_closed = df[df["split"] == "closed"][MATRIX_COLS].corr(method="pearson").to_numpy()

    cov_limit = float(np.max(np.abs(cov_all)))
    _draw_matrix(axes[0, 0], corr_all, MATRIX_LABELS, "Pooled Pearson Correlation ($r$)", "coolwarm", -1.0, 1.0, ".2f")
    _draw_matrix(axes[0, 1], cov_all, MATRIX_LABELS, "Pooled Covariance Matrix", "PuOr", -cov_limit, cov_limit, ".1f")
    _draw_matrix(axes[1, 0], corr_open, MATRIX_LABELS, "Open-Eyes Pearson Correlation ($r$, n=1,795)", "coolwarm", -1.0, 1.0, ".2f")
    _draw_matrix(axes[1, 1], corr_closed, MATRIX_LABELS, "Closed-Eyes Pearson Correlation ($r$, n=1,306)", "coolwarm", -1.0, 1.0, ".2f")

    fig.suptitle(
        "Step 2: Correlation & Covariance Structure Across Confidence, Energy, Scale, and Normalized Error",
        fontsize=13, color=INK,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_analysis(
    processed_path: Path = PROCESSED_PATH,
    table_path: Path = TABLE_PATH,
    scatter_path: Path = FIG_SCATTER_PATH,
    matrix_path: Path = FIG_MATRIX_PATH,
) -> pd.DataFrame:
    df = pd.read_parquet(processed_path)
    assert set(df["split"].unique()) == {"open", "closed"}, f"Unexpected splits: {df['split'].unique()}"

    rows: list[dict[str, object]] = []
    subsets = [("all", df), ("open", df[df["split"] == "open"]), ("closed", df[df["split"] == "closed"])]
    for split_name, sub in subsets:
        for signal_col in SIGNALS:
            for error_col in ERROR_METRICS:
                rows.append(compute_pair_stats(sub, split_name, signal_col, error_col))

    metrics_df = pd.DataFrame(rows)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(table_path, index=False)

    plot_confidence_vs_error(df, metrics_df, scatter_path)
    plot_matrices(df, matrix_path)
    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-path", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--table-path", type=Path, default=TABLE_PATH)
    parser.add_argument("--scatter-path", type=Path, default=FIG_SCATTER_PATH)
    parser.add_argument("--matrix-path", type=Path, default=FIG_MATRIX_PATH)
    args = parser.parse_args()

    metrics_df = run_analysis(args.processed_path, args.table_path, args.scatter_path, args.matrix_path)
    print(f"Saved metrics table: {args.table_path} (rows={len(metrics_df)})")
    print(f"Saved figures:       {args.scatter_path}, {args.matrix_path}")
    focus = metrics_df[
        (metrics_df["signal"].isin(["conf_1", "heatmap_energy_1"]))
        & (metrics_df["error_metric"].isin(["err_decode_r_iris_pct", "err_decode_d02_pct", "err_geom_r_iris_pct"]))
    ][["split", "signal", "error_metric", "covariance", "pearson_r", "spearman_rho", "kendall_tau", "mutual_info", "r2_linear", "ause"]]
    print("\nKey pairs:")
    print(focus.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
