"""Reproduce the FFHQ alignment and descriptor-evaluation figures for Tasks 2–3."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.crop_transform import apply_transform, fit_similarity, refined_peaks
from src.heatmap_moments import expected_coordinates


def alignment_example(row: pd.Series, data: Path) -> tuple[np.ndarray, ...]:
    """Reconstruct the full-image and crop coordinates for one frozen eye."""
    split = data / "ffhq"
    points = np.loadtxt(data / "ground_truth/FFHQ_00_01/annotations_pts"
                        / f"{row.face_id}_{row.eye[0]}_pts.txt").T
    pair = np.load(split / "output" / row.bucket / f"{row.face_id}_final_coords.npy", allow_pickle=True)
    detector = np.asarray(pair[0 if row.eye == "left" else 1], dtype=float)
    heatmaps = np.load(split / row.heatmap)
    peaks = refined_peaks(heatmaps)
    transform = fit_similarity(detector, peaks)
    return points, detector, apply_transform(transform, points), peaks, heatmaps[:, :, 1]


def plot_alignment(cohort: pd.DataFrame, data: Path, path: Path) -> None:
    row = cohort.loc[cohort.nme_pct_d02.idxmax()]
    points, detector, mapped, peaks, plane = alignment_example(row, data)
    estimate = expected_coordinates(plane)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    ax = axes[0, 0]
    ax.scatter(*detector.T, facecolors="none", edgecolors="#6951a3", label="Detector points")
    ax.scatter(*points.T, marker="+", color="#00675b", label="Human points 0–2")
    ax.plot(*points[[0, 2]].T, color="#00675b", linestyle=":", label="Human canthus span")
    ax.set(title="Full-image coordinates", xlabel="x (image px)", ylabel="y (image px)", aspect="equal")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=2)
    ax = axes[0, 1]
    ax.imshow(plane, cmap="Greys", origin="upper", vmin=0, vmax=1)
    ax.scatter(*peaks.T, facecolors="none", edgecolors="#6951a3", label="Refined peaks")
    ax.scatter(*mapped.T, marker="+", color="#00675b", label="Mapped human points")
    ax.scatter(*estimate, facecolors="none", edgecolors="#bc522a", marker="s", label="Softmax mean")
    ax.plot(*np.stack([estimate, mapped[1]]).T, color="#bc522a")
    ax.set(title=f"Crop alignment · fit RMSE {row.crop_fit_rmse_px:.3f} px",
           xlabel="x (crop px)", ylabel="y (crop px)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=2)
    for ax, field, label in [
        (axes[1, 0], "nme_pct_d02", "Landmark 1 error (% of human canthus span)"),
        (axes[1, 1], "l2_crop_px", "Landmark 1 error (crop px)"),
    ]:
        ax.hist(cohort[field], bins=14, color="#287a8a", edgecolor="white")
        ax.axvline(row[field], color="#bc522a", linestyle="--", label="Aligned example")
        ax.set(xlabel=label, ylabel="Eyes")
        ax.legend(fontsize=8)
    fig.suptitle(f"FFHQ cohort alignment and localization error · {len(cohort)} eyes")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_descriptor_metrics(benchmark: pd.DataFrame, path: Path) -> None:
    names = {
        "confidence_1": "Detector confidence", "energy": "Heatmap energy",
        "cov_lambda2_over_d02_sq": "Minor covariance eigenvalue",
        "ere_over_d02": "Normalized ERE", "radial_mass_5": "Radial mass at 5 cells",
        "gaussian_mse": "Local Gaussian MSE", "gaussian_kl": "Local Gaussian KL",
        "ridge_baseline": "Ridge baseline", "ridge_plus_local": "Ridge + local",
        "ridge_plus_multimodal": "Ridge + local + multimodal",
    }
    data = benchmark.loc[benchmark.scope.eq("fold_mean")].set_index("descriptor").loc[list(names)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), sharey=True, layout="constrained")
    for ax, field, label in zip(axes, ("spearman_rho", "pearson_r", "ause"),
                               ("Spearman ρ", "Pearson r", "AUSE (NME pp)")):
        ax.barh(list(names.values()), data[field], color="#287a8a")
        ax.axvline(0, color="0.35", lw=0.8)
        ax.set(xlabel=label)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Landmark 1 descriptor benchmark · mean across five held-out face folds")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/iris_confidence")
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/processed/ffhq_landmark1_cohort.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(args.cohort, dtype={"face_id": str, "bucket": str})
    plot_alignment(cohort, args.data_dir, figures / "task2_ffhq_alignment_and_error.png")
    benchmark = pd.read_csv(args.output_dir / "tables/task3_single_pass_descriptor_benchmark.csv")
    plot_descriptor_metrics(benchmark, figures / "task3_landmark1_correlations_and_ause.png")


if __name__ == "__main__":
    main()
