"""Reproducible Phase 1 baseline for Landmark 1 (Iris Center)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import EyeDataLoader, EyeSample
from src.heatmap_moments import heatmap_moments

TARGET_LANDMARK = 1


def ause(confidence: np.ndarray, errors: np.ndarray) -> float:
    """Area between confidence-based and oracle sparsification risk curves."""
    order = np.argsort(-confidence)
    risk = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    oracle = np.cumsum(np.sort(errors)) / np.arange(1, len(errors) + 1)
    return float(np.mean(risk - oracle))


def expected_calibration_error(confidence: np.ndarray, errors: np.ndarray) -> float:
    """ECE for confidence-calibrated success at the scale-invariant threshold."""
    confidence = np.clip(confidence, 0.0, 1.0)
    correct = (errors <= 0.05).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    result = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidence >= low) & (confidence <= high if high == 1 else confidence < high)
        if np.any(mask):
            result += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(result)


def evaluate_sample(sample: EyeSample) -> dict[str, object]:
    if sample.heatmap.shape != (64, 64, 7):
        raise ValueError(f"{sample.heatmap_path} violates heatmap contract")
    if sample.final_coords.shape != (7, 2):
        raise ValueError(f"{sample.heatmap_path} violates coordinate contract")
    moments = heatmap_moments(sample.heatmap[:, :, TARGET_LANDMARK])
    predicted = np.asarray(moments["mean"])
    coords = _coordinates_in_heatmap_space(sample)
    if coords is None:
        return {
            "split": sample.split, "sample_id": sample.sample_id, "eye": sample.eye,
            "confidence": float(sample.confidence_scores[TARGET_LANDMARK]),
            "ere_1": float(moments["ere"]), "entropy_1": float(moments["entropy"]),
            "anisotropy_1": float(moments["anisotropy"]), "pdr_1": float(moments["pdr"]),
            "imc_1": float(moments["imc"]), "graph_residual_iris": float("nan"),
            "predicted_x": float(predicted[0]), "predicted_y": float(predicted[1]),
            "target_x": float("nan"), "target_y": float("nan"), "d02": float("nan"),
            "l2_pixel_error": float("nan"), "l2_normalized_error": float("nan"),
            "failure": float("nan"), "heatmap": sample.heatmap[:, :, TARGET_LANDMARK],
            "image_path": str(sample.image_path),
        }
    target = coords[TARGET_LANDMARK]
    d02 = float(np.linalg.norm(coords[0] - coords[2]))
    if d02 <= 0:
        raise ValueError(f"Non-positive inter-canthal distance in {sample.sample_id}")
    pixel_error = float(np.linalg.norm(predicted - target))
    normalized_error = pixel_error / d02
    graph_target = coords[3:7].mean(axis=0)
    graph_residual = float(np.linalg.norm(target - graph_target) / d02)
    return {
        "split": sample.split,
        "sample_id": sample.sample_id,
        "eye": sample.eye,
        "confidence": float(sample.confidence_scores[TARGET_LANDMARK]),
        "ere_1": float(moments["ere"]),
        "entropy_1": float(moments["entropy"]),
        "anisotropy_1": float(moments["anisotropy"]),
        "pdr_1": float(moments["pdr"]),
        "imc_1": float(moments["imc"]),
        "graph_residual_iris": graph_residual,
        "predicted_x": float(predicted[0]),
        "predicted_y": float(predicted[1]),
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "d02": d02,
        "l2_pixel_error": pixel_error,
        "l2_normalized_error": normalized_error,
        "failure": int(pixel_error > 1.0 or normalized_error > 0.05),
        "heatmap": sample.heatmap[:, :, TARGET_LANDMARK],
        "image_path": str(sample.image_path),
    }


def _coordinates_in_heatmap_space(sample: EyeSample) -> np.ndarray | None:
    """Map FFHQ full-image coordinates into its 64-pixel eye crop."""
    coords = np.asarray(sample.final_coords, dtype=float)
    if sample.split != "ffhq":
        return coords
    box_path = (
        PROJECT_ROOT / "data" / "raw" / "iris_confidence" / "ground_truth"
        / "FFHQ_00_01" / "annotations_box" / f"{sample.sample_id}_{sample.eye}.txt"
    )
    if not box_path.exists():
        return None
    box = np.loadtxt(box_path, dtype=float)
    if box.shape != (2, 2):
        return None
    top_left, bottom_right = box
    extent = bottom_right - top_left
    if np.any(extent <= 0):
        raise ValueError(f"Invalid crop box in {box_path}")
    return (coords - top_left) / extent * 63.0


def save_figures(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = [row for row in rows if np.isfinite(float(row["l2_pixel_error"]))]
    errors = np.asarray([row["l2_pixel_error"] for row in valid], dtype=float)
    confidence = np.asarray([row["confidence"] for row in valid], dtype=float)
    ere = np.asarray([row["ere_1"] for row in valid], dtype=float)
    order = np.argsort(-confidence)
    coverage = np.arange(1, len(valid) + 1) / len(valid)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverage, np.cumsum(errors[order]) / np.arange(1, len(valid) + 1), label="FittingBox confidence")
    ax.plot(coverage, np.cumsum(np.sort(errors)) / np.arange(1, len(valid) + 1), label="Oracle")
    ax.set(xlabel="Coverage", ylabel="Mean L2 pixel error", title="Landmark 1 risk-coverage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "phase1_landmark1_risk_coverage.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(confidence, errors, s=10, alpha=0.35, label="FittingBox confidence")
    ax.scatter(ere, errors, s=10, alpha=0.35, label="ERE_1")
    ax.set(xlabel="Predicted confidence / ERE_1", ylabel="Measured L2 pixel error", title="Landmark 1 error scatter")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "phase1_landmark1_error_scatter.png", dpi=300)
    plt.close(fig)


def run(input_path: Path | None = None) -> list[dict[str, object]]:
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
    loader = EyeDataLoader(PROJECT_ROOT / "data" / "raw" / "iris_confidence")
    return [evaluate_sample(sample) for sample in loader.iter_samples()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional contract-compatible .npz archive.")
    args = parser.parse_args()
    rows = run(args.input)
    if not rows:
        raise RuntimeError("No complete heatmap/output pairs were found in the configured dataset.")
    table_dir = PROJECT_ROOT / "outputs" / "tables"
    figure_dir = PROJECT_ROOT / "outputs" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [key for key, value in rows[0].items() if not isinstance(value, np.ndarray)]
    with (table_dir / "phase1_baseline_landmark1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fieldnames} for row in rows])
    save_figures(rows, figure_dir)
    valid = [row for row in rows if np.isfinite(float(row["l2_pixel_error"]))]
    confidence = np.asarray([row["confidence"] for row in valid], dtype=float)
    errors = np.asarray([row["l2_pixel_error"] for row in valid], dtype=float)
    normalized = np.asarray([row["l2_normalized_error"] for row in valid], dtype=float)
    ere = np.asarray([row["ere_1"] for row in valid], dtype=float)
    failure = np.asarray([row["failure"] for row in valid], dtype=int)
    rho = float(spearmanr(confidence, errors).statistic)
    pearson = float(pearsonr(confidence, errors).statistic)
    auroc = float(roc_auc_score(failure, -confidence)) if len(np.unique(failure)) > 1 else float("nan")
    print("Phase 1 Landmark 1 evaluation")
    print(f"samples={len(rows)} | evaluable={len(valid)} | mean_pixel_error={errors.mean():.4f} | mean_normalized_error={normalized.mean():.6f}")
    print("metric,value")
    print(f"spearman_rho,{rho:.6f}")
    print(f"pearson_r,{pearson:.6f}")
    print(f"ause,{ause(confidence, errors):.6f}")
    print(f"failure_auroc,{auroc:.6f}")
    print(f"ece,{expected_calibration_error(confidence, normalized):.6f}")
    print(f"mean_ere_1,{ere.mean():.6f}")


if __name__ == "__main__":
    main()
