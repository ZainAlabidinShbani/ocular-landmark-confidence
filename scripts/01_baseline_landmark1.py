"""Reproducible Phase 1 baseline for Landmark 1 (Iris Center)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Ellipse
import numpy as np
from scipy.stats import pearsonr, spearmanr
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop_transform import apply_transform, fit_similarity, refined_peaks, transform_rmse
from src.data_loader import EyeDataLoader, EyeSample
from src.heatmap_moments import heatmap_moments

TARGET_LANDMARK = 1
BETA = 10.0  # spatial-softmax sharpness
TEMPERATURE = 1.0
FAILURE_PIXEL_THRESHOLD = 1.0  # heatmap px
FAILURE_NORMALIZED_THRESHOLD = 0.05  # fraction of d_02; also the ECE success threshold
ECE_BINS = 10
MIN_CORRELATION_SAMPLES = 3
MAX_CROP_FIT_RMSE = 1.0  # heatmap px; worse fits mean the detector itself failed
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "iris_confidence"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth" / "FFHQ_00_01"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def spearman_correlation(
    a: np.ndarray, b: np.ndarray, min_samples: int = MIN_CORRELATION_SAMPLES,
) -> tuple[float, float]:
    """Return Spearman ``(rho, two-sided p)`` between paired 1-D samples ``a`` and ``b``.

    Conventions:
    * ties receive average ranks (SciPy's default);
    * mismatched shapes, non-finite values or fewer than ``min_samples`` pairs raise ``ValueError``;
    * a constant input has no defined rank correlation and returns ``(nan, nan)`` without a warning.

    For ``(c_1, e_1)`` a *negative* rho is desired (higher confidence, lower error); for
    ``(ERE_1, e_1)`` a *positive* rho is desired.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"Spearman inputs must be paired 1-D arrays; got {a.shape} and {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Spearman inputs must be finite")
    if len(a) < min_samples:
        raise ValueError(f"Spearman correlation needs at least {min_samples} pairs; got {len(a)}")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan"), float("nan")
    result = spearmanr(a, b)
    return float(result.statistic), float(result.pvalue)


def ause(confidence: np.ndarray, errors: np.ndarray) -> float:
    """Area between confidence-based and oracle sparsification risk curves."""
    order = np.argsort(-confidence)
    risk = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    oracle = np.cumsum(np.sort(errors)) / np.arange(1, len(errors) + 1)
    return float(np.mean(risk - oracle))


def reliability_bins(confidence: np.ndarray, errors: np.ndarray, n_bins: int = ECE_BINS) -> np.ndarray:
    """Return ``(n_nonempty, 3)`` rows of ``(mean confidence, success rate, sample fraction)``.

    Equal-width confidence bins on ``[0, 1]``; success is ``errors <= 0.05`` (normalised error).
    """
    confidence = np.clip(confidence, 0.0, 1.0)
    correct = (errors <= FAILURE_NORMALIZED_THRESHOLD).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidence >= low) & (confidence <= high if high == 1 else confidence < high)
        if np.any(mask):
            rows.append((confidence[mask].mean(), correct[mask].mean(), mask.mean()))
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def expected_calibration_error(confidence: np.ndarray, errors: np.ndarray) -> float:
    """ECE for confidence-calibrated success at the scale-invariant threshold."""
    bins = reliability_bins(confidence, errors)
    return float(np.sum(bins[:, 2] * np.abs(bins[:, 0] - bins[:, 1])))


def evaluate_sample(sample: EyeSample, ground_truth_dir: Path | None = None) -> dict[str, object]:
    if sample.heatmap.shape != (64, 64, 7):
        raise ValueError(f"{sample.heatmap_path} violates heatmap contract")
    if sample.final_coords.shape != (7, 2):
        raise ValueError(f"{sample.heatmap_path} violates coordinate contract")
    moments = heatmap_moments(sample.heatmap[:, :, TARGET_LANDMARK], beta=BETA, temperature=TEMPERATURE)
    predicted = np.asarray(moments["mean"])
    coords, target_source, fit_rmse = _coordinates_in_heatmap_space(sample, ground_truth_dir)
    row: dict[str, object] = {
        "split": sample.split,
        "sample_id": sample.sample_id,
        "eye": sample.eye,
        "confidence": float(sample.confidence_scores[TARGET_LANDMARK]),
        "ere_1": float(moments["ere"]),
        "entropy_1": float(moments["entropy"]),
        "anisotropy_1": float(moments["anisotropy"]),
        "pdr_1": float(moments["pdr"]),
        "imc_1": float(moments["imc"]),
        "graph_residual_iris": float("nan"),
        "predicted_x": float(predicted[0]),
        "predicted_y": float(predicted[1]),
        "target_x": float("nan"),
        "target_y": float("nan"),
        "target_source": target_source,
        "crop_fit_rmse": fit_rmse,
        "d02": float("nan"),
        "l2_pixel_error": float("nan"),
        "l2_normalized_error": float("nan"),
        "failure": float("nan"),
        "heatmap": sample.heatmap[:, :, TARGET_LANDMARK],
        "image_path": str(sample.image_path),
    }
    if coords is None:
        return row
    target = coords[TARGET_LANDMARK]
    d02 = float(np.linalg.norm(coords[0] - coords[2]))
    if d02 <= 0:
        raise ValueError(f"Non-positive inter-canthal distance in {sample.sample_id}")
    pixel_error = float(np.linalg.norm(predicted - target))
    normalized_error = pixel_error / d02
    graph_target = coords[3:7].mean(axis=0)
    row.update({
        "graph_residual_iris": float(np.linalg.norm(target - graph_target) / d02),
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "d02": d02,
        "l2_pixel_error": pixel_error,
        "l2_normalized_error": normalized_error,
        "failure": int(pixel_error > FAILURE_PIXEL_THRESHOLD or normalized_error > FAILURE_NORMALIZED_THRESHOLD),
    })
    return row


def _coordinates_in_heatmap_space(
    sample: EyeSample, ground_truth_dir: Path | None = None,
) -> tuple[np.ndarray | None, str, float]:
    """Return ``(coords, target_source, crop_fit_rmse)`` with coords in the 64-px heatmap frame.

    Open/closed outputs are already in the heatmap frame and have no human annotation, so the
    detector's own coordinates are the target. FFHQ outputs are in full-image pixels: the crop
    transform is recovered by fitting a similarity from the 7 detector coordinates to the refined
    heatmap peaks, and the human annotations of landmarks 0-2 are mapped through it. Eyes without
    annotations, or whose fit residual exceeds ``MAX_CROP_FIT_RMSE``, are not evaluable.
    """
    coords = np.asarray(sample.final_coords, dtype=float)
    if sample.split != "ffhq":
        return coords, "detector", float("nan")
    ground_truth_dir = GROUND_TRUTH_DIR if ground_truth_dir is None else ground_truth_dir
    annotation_path = ground_truth_dir / "annotations_pts" / f"{sample.sample_id}_{sample.eye[0]}_pts.txt"
    if not annotation_path.exists():
        return None, "none", float("nan")
    annotated = np.loadtxt(annotation_path, dtype=float)
    if annotated.shape != (2, 3):
        raise ValueError(f"{annotation_path} must hold a 2x3 (x row, y row) array")
    peaks = refined_peaks(sample.heatmap)
    transform = fit_similarity(coords, peaks)
    fit_rmse = transform_rmse(transform, coords, peaks)
    if fit_rmse > MAX_CROP_FIT_RMSE:
        return None, "annotation", fit_rmse
    mapped = apply_transform(transform, coords)
    mapped[:3] = apply_transform(transform, annotated.T)
    return mapped, "annotation", fit_rmse


SPLIT_COLORS = {"open": "#2a78d6", "closed": "#eb6834", "ffhq": "#1baf7a", "archive": "#2a78d6"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "ramp_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _valid(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if np.isfinite(float(row["l2_pixel_error"]))]


def compute_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    """Aggregate Landmark 1 metrics over the evaluable subset of ``rows``."""
    valid = _valid(rows)
    confidence = np.asarray([row["confidence"] for row in valid], dtype=float)
    errors = np.asarray([row["l2_pixel_error"] for row in valid], dtype=float)
    normalized = np.asarray([row["l2_normalized_error"] for row in valid], dtype=float)
    ere = np.asarray([row["ere_1"] for row in valid], dtype=float)
    failure = np.asarray([row["failure"] for row in valid], dtype=int)
    rho, rho_p = spearman_correlation(confidence, errors)
    rho_ere, rho_ere_p = spearman_correlation(ere, errors)
    constant = np.ptp(confidence) == 0 or np.ptp(errors) == 0
    return {
        "n_samples": len(rows),
        "n_evaluable": len(valid),
        "spearman_rho": rho,
        "pearson_r": float("nan") if constant else float(pearsonr(confidence, errors).statistic),
        "ause": ause(confidence, errors),
        "failure_auroc": float(roc_auc_score(failure, -confidence)) if len(np.unique(failure)) > 1 else float("nan"),
        "ece": expected_calibration_error(confidence, normalized),
        "mean_ere_1": float(ere.mean()),
        "mean_l2_pixel_error": float(errors.mean()),
        "mean_l2_normalized_error": float(normalized.mean()),
        "failure_rate": float(failure.mean()),
        "n_failures": int(failure.sum()),
        "spearman_p": rho_p,
        "spearman_rho_ere_1": rho_ere,
        "spearman_p_ere_1": rho_ere_p,
    }


def _save_risk_coverage(valid: list[dict[str, object]], path: Path) -> None:
    errors = np.asarray([row["l2_pixel_error"] for row in valid], dtype=float)
    confidence = np.asarray([row["confidence"] for row in valid], dtype=float)
    counts = np.arange(1, len(valid) + 1)
    coverage = counts / len(valid)
    risk = np.cumsum(errors[np.argsort(-confidence)]) / counts
    oracle = np.cumsum(np.sort(errors)) / counts
    sparsification = risk - oracle
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    left.plot(coverage, risk, color=SPLIT_COLORS["open"], linewidth=2, label="Ranked by detector confidence $c_1$")
    left.plot(coverage, oracle, color=MUTED, linewidth=2, linestyle="--", label="Oracle (ranked by true error)")
    # Random rejection: the expected risk of a uniformly random subset is the overall mean error.
    left.plot(coverage, np.full_like(coverage, errors.mean()), color=MUTED, linewidth=1.5, linestyle=":",
              label=f"Random rejection (mean = {errors.mean():.2f} px)")
    left.set(xlabel="Coverage (fraction of samples retained)", ylabel="Mean L2 pixel error of retained set (px)",
             title="Risk-coverage curve", xlim=(0, 1), ylim=(0, None))
    left.legend(frameon=False, fontsize=9, loc="center left")
    right.fill_between(coverage, 0, sparsification, color=SPLIT_COLORS["open"], alpha=0.18, linewidth=0)
    right.plot(coverage, sparsification, color=SPLIT_COLORS["open"], linewidth=2)
    right.text(0.03, 0.97, f"AUSE = {sparsification.mean():.4f} px\nN = {len(valid):,} evaluable",
               transform=right.transAxes, ha="left", va="top", fontsize=10, color=INK)
    right.set(xlabel="Coverage (fraction of samples retained)", ylabel="Sparsification error (px)",
              title="Sparsification error vs coverage", xlim=(0, 1), ylim=(0, None))
    for ax in (left, right):
        _style(ax)
    fig.suptitle("Landmark 1 (iris centre): selective-prediction quality of $c_1$", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _save_error_scatter(valid: list[dict[str, object]], path: Path) -> None:
    errors = np.asarray([row["l2_pixel_error"] for row in valid], dtype=float)
    splits = np.asarray([row["split"] for row in valid])
    floor = 1e-2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[1].sharey(axes[0])
    for ax, key, label in ((axes[0], "confidence", "Detector confidence $c_1$"),
                           (axes[1], "ere_1", "Expected radial error ERE$_1$ (px)")):
        values = np.asarray([row[key] for row in valid], dtype=float)
        for split in dict.fromkeys(splits):
            mask = splits == split
            ax.scatter(values[mask], np.maximum(errors[mask], floor), s=7, alpha=0.45, linewidths=0,
                       color=SPLIT_COLORS.get(split, MUTED), label=f"{split} (n={mask.sum():,})")
        rho, _ = spearman_correlation(values, errors)
        ax.text(0.03, 0.97, f"Spearman $\\rho$ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=10, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
        ax.set_yscale("log")
        ax.set(xlabel=label)
        _style(ax)
    axes[0].set_ylabel("Measured L2 pixel error (px, log scale)")
    axes[1].tick_params(labelleft=False)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right", markerscale=2.5)
    _plot_reliability(axes[2], valid, splits)
    fig.suptitle("Landmark 1: predicted uncertainty vs measured localisation error", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_reliability(ax: plt.Axes, valid: list[dict[str, object]], splits: np.ndarray) -> None:
    """Reliability diagram of c_1 against success (e_norm <= 0.05), with the ECE binning."""
    confidence = np.asarray([row["confidence"] for row in valid], dtype=float)
    normalized = np.asarray([row["l2_normalized_error"] for row in valid], dtype=float)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle="--", label="Perfect calibration")
    groups = [(split, splits == split, SPLIT_COLORS.get(split, MUTED), 1.8) for split in dict.fromkeys(splits)]
    groups.append(("pooled", np.ones(len(valid), dtype=bool), INK, 2.2))
    for name, mask, color, width in groups:
        bins = reliability_bins(confidence[mask], normalized[mask])
        ece = expected_calibration_error(confidence[mask], normalized[mask])
        ax.plot(bins[:, 0], bins[:, 1], color=color, linewidth=width, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=f"{name} (ECE = {ece:.3f})")
    ax.set(xlabel="Mean detector confidence $c_1$ in bin", ylabel="Empirical success rate ($\\tilde e_1 \\leq 0.05$)",
           title="Calibration curve (10 equal-width bins)", xlim=(0, 1), ylim=(-0.02, 1.02))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)


def _covariance_ellipse(ax: plt.Axes, mean: np.ndarray, covariance: np.ndarray, k: float, **kwargs) -> None:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    width, height = 2 * k * np.sqrt(eigenvalues[::-1])
    ax.add_patch(Ellipse(mean, width, height, angle=angle, fill=False, **kwargs))


def _save_heatmap_distribution(valid: list[dict[str, object]], path: Path) -> None:
    splits = list(dict.fromkeys(row["split"] for row in valid))
    fig, axes = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 4.4), squeeze=False)
    for ax, split in zip(axes[0], splits):
        members = [row for row in valid if row["split"] == split]
        ere = np.asarray([row["ere_1"] for row in members], dtype=float)
        row = members[int(np.argsort(ere)[len(ere) // 2])]  # median-ERE_1 representative
        moments = heatmap_moments(np.asarray(row["heatmap"]), beta=BETA, temperature=TEMPERATURE)
        probabilities = np.asarray(moments["probabilities"])
        image = ax.imshow(probabilities, cmap=HEATMAP_CMAP, origin="upper",
                          norm=LogNorm(vmin=probabilities.min(), vmax=probabilities.max()))
        mean = np.asarray(moments["mean"])
        for k, style in ((1, "-"), (2, "--"), (3, ":")):
            _covariance_ellipse(ax, mean, np.asarray(moments["covariance"]), k,
                                edgecolor=SPLIT_COLORS["closed"], linewidth=1.6, linestyle=style, label=f"{k}$\\sigma$")
        ax.plot(*mean, marker="x", color=INK, markersize=8, linestyle="none", label="Softmax mean $\\hat{\\mu}_1$")
        ax.plot(row["target_x"], row["target_y"], marker="+", color=SPLIT_COLORS["ffhq"], markersize=11,
                markeredgewidth=2, linestyle="none", label="Target $p_1$")
        ax.set_title(f"{split}: {row['sample_id']} ({row['eye']})\nERE$_1$={row['ere_1']:.2f} px, "
                     f"$c_1$={row['confidence']:.3f}, err={row['l2_pixel_error']:.2f} px\n"
                     f"PDR={row['pdr_1']:.3f}, anisotropy $\\lambda_1/\\lambda_2$={row['anisotropy_1']:.2f}",
                     fontsize=9, color=INK)
        ax.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5), xlabel="x (heatmap px)", ylabel="y (heatmap px)")
        ax.tick_params(colors=MUTED, labelsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label("$P_1(x, y)$ (log scale)", fontsize=8)
    axes[0][0].legend(frameon=True, fontsize=7, loc="lower left", framealpha=0.85)
    fig.suptitle("Spatial-softmax distribution $P_1$ with covariance ellipses (median-ERE$_1$ sample per split)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_figures(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = _valid(rows)
    _save_risk_coverage(valid, output_dir / "phase1_landmark1_risk_coverage.png")
    _save_error_scatter(valid, output_dir / "phase1_landmark1_error_scatter.png")
    _save_heatmap_distribution(valid, output_dir / "phase1_landmark1_heatmap_distribution.png")


def run(input_path: Path | None = None, data_dir: Path = DATA_DIR) -> list[dict[str, object]]:
    if input_path is not None:
        with np.load(input_path, allow_pickle=True) as archive:
            heatmaps = np.asarray(archive["heatmaps"], dtype=np.float32)
            coords = np.asarray(archive["final_coords"], dtype=float)
        EyeDataLoader.validate_shapes(heatmaps, coords)
        rows = []
        for index in range(len(heatmaps)):
            sample = EyeSample("archive", str(index), "unknown", input_path, input_path, heatmaps[index], coords[index], np.ones(7))
            rows.append(evaluate_sample(sample))
        return rows
    loader = EyeDataLoader(data_dir)
    ground_truth_dir = data_dir / "ground_truth" / "FFHQ_00_01"
    return [evaluate_sample(sample, ground_truth_dir) for sample in loader.iter_samples()]



METRIC_TABLE = (
    ("Total Samples", "n_samples", "samples", "{:d}"),
    ("Evaluable Samples", "n_evaluable", "samples", "{:d}"),
    ("Spearman Rank Correlation (rho)", "spearman_rho", "coefficient", "{:.6f}"),
    ("Pearson Correlation (r)", "pearson_r", "coefficient", "{:.6f}"),
    ("AUSE", "ause", "area", "{:.6f}"),
    ("Failure Detection AUROC", "failure_auroc", "area", "{:.6f}"),
    ("ECE", "ece", "error", "{:.6f}"),
    ("Mean ERE_1", "mean_ere_1", "px", "{:.6f}"),
)


def write_tables(rows: list[dict[str, object]], table_dir: Path) -> dict[str, dict[str, float]]:
    """Write the aggregate metric table, the per-split breakdown, and per-sample rows."""
    table_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"all": compute_metrics(rows)}
    for split in dict.fromkeys(row["split"] for row in rows):
        split_rows = [row for row in rows if row["split"] == split]
        n_evaluable = len(_valid(split_rows))
        metrics[split] = (compute_metrics(split_rows) if n_evaluable >= MIN_CORRELATION_SAMPLES
                          else {"n_samples": len(split_rows), "n_evaluable": n_evaluable})
    with (table_dir / "phase1_baseline_landmark1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        for label, key, unit, fmt in METRIC_TABLE:
            writer.writerow([label, fmt.format(metrics["all"][key]), unit])
    fields = ["split"] + list(metrics["all"])
    with (table_dir / "phase1_baseline_landmark1_by_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        for split, values in metrics.items():
            writer.writerow({"split": split, **{key: (f"{value:.6g}" if isinstance(value, float) else value)
                                                for key, value in values.items()}})
    fieldnames = [key for key, value in rows[0].items() if not isinstance(value, np.ndarray)]
    with (table_dir / "phase1_baseline_landmark1_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fieldnames} for row in rows])
    return metrics


def exclusion_counts(rows: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    """Count non-evaluable samples per split by reason."""
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        if np.isfinite(float(row["l2_pixel_error"])):
            continue
        reason = "no_annotation" if row["target_source"] == "none" else "crop_fit_rejected"
        split_counts = counts.setdefault(str(row["split"]), {})
        split_counts[reason] = split_counts.get(reason, 0) + 1
    return counts


def _portable(path: Path) -> str:
    """Path relative to the project root when possible, so logs carry no machine-local prefix."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def write_run_log(rows: list[dict[str, object]], table_dir: Path, source: Path) -> Path:
    """Write this run's configuration, environment and per-split exclusions as ``key,value`` rows.

    The pipeline has no stochastic component, so reruns on the same inputs give identical tables.
    """
    table_dir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, object]] = [
        ("script", "scripts/01_baseline_landmark1.py"),
        ("source", _portable(source)),
        ("target_landmark", TARGET_LANDMARK),
        ("softmax_beta", BETA),
        ("softmax_temperature", TEMPERATURE),
        ("failure_pixel_threshold_px", FAILURE_PIXEL_THRESHOLD),
        ("failure_normalized_threshold", FAILURE_NORMALIZED_THRESHOLD),
        ("ece_bins", ECE_BINS),
        ("min_correlation_samples", MIN_CORRELATION_SAMPLES),
        ("max_crop_fit_rmse_px", MAX_CROP_FIT_RMSE),
        ("normalization", "d_02 = ||p_0 - p_2||_2 in the 64-px heatmap frame"),
        ("spearman_ties", "average ranks"),
        ("stochastic_components", "none"),
        ("python", platform.python_version()),
        ("numpy", np.__version__),
        ("scipy", scipy.__version__),
        ("scikit_learn", sklearn.__version__),
        ("matplotlib", matplotlib.__version__),
    ]
    for split in dict.fromkeys(str(row["split"]) for row in rows):
        split_rows = [row for row in rows if row["split"] == split]
        entries.append((f"samples.{split}", len(split_rows)))
        entries.append((f"evaluable.{split}", len(_valid(split_rows))))
    for split, reasons in exclusion_counts(rows).items():
        for reason, count in sorted(reasons.items()):
            entries.append((f"excluded.{split}.{reason}", count))
    path = table_dir / "phase1_baseline_landmark1_run_log.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        writer.writerows(entries)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional contract-compatible .npz archive.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="Dataset root holding open/, closed/, ffhq/ and ground_truth/.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Root directory for tables/ and figures/.")
    args = parser.parse_args()
    rows = run(args.input, args.data_dir)
    if not rows:
        raise RuntimeError("No complete heatmap/output pairs were found in the configured dataset.")
    metrics = write_tables(rows, args.output_dir / "tables")
    write_run_log(rows, args.output_dir / "tables", args.input if args.input is not None else args.data_dir)
    save_figures(rows, args.output_dir / "figures")
    overall = metrics["all"]
    print("Phase 1 Landmark 1 evaluation")
    print(f"samples={overall['n_samples']} | evaluable={overall['n_evaluable']} | "
          f"mean_pixel_error={overall['mean_l2_pixel_error']:.4f} | "
          f"mean_normalized_error={overall['mean_l2_normalized_error']:.6f}")
    print("metric,value")
    for key in ("spearman_rho", "pearson_r", "ause", "failure_auroc", "ece", "mean_ere_1"):
        print(f"{key},{overall[key]:.6f}")


if __name__ == "__main__":
    main()
