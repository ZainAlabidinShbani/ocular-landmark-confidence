"""Phase 1 baseline evaluation for Landmark 1 (Iris Center)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.heatmap_moments import expected_radial_error, spatial_softmax


TARGET_LANDMARK = 1


def compute_ere_1(heatmap_1: np.ndarray, target_coord: np.ndarray) -> float:
    """Compute Expected Radial Error for a single Landmark 1 heatmap."""
    return expected_radial_error(heatmap_1, target_coord)


def confidence_from_heatmap(heatmap_1: np.ndarray) -> float:
    """Return a simple confidence proxy: the maximum spatial-softmax probability."""
    return float(np.max(spatial_softmax(heatmap_1)))


def baseline_spearman(
    confidence_scores: np.ndarray, l2_pixel_errors: np.ndarray
) -> tuple[float, float]:
    """Correlate detector confidence with localization error.

    A negative coefficient is expected when higher confidence corresponds to
    lower localization error.
    """
    result = spearmanr(confidence_scores, l2_pixel_errors)
    return float(result.statistic), float(result.pvalue)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional .npz containing heatmaps and final_coords arrays.",
    )
    args = parser.parse_args()

    if args.input is None:
        print("Baseline ready. Provide --input with an archive containing heatmaps and final_coords.")
        return

    with np.load(args.input) as archive:
        heatmaps = archive["heatmaps"]
        final_coords = archive["final_coords"]

    if heatmaps.ndim != 4 or heatmaps.shape[1:] != (64, 64, 7):
        raise ValueError("heatmaps must have shape (N, 64, 64, 7)")
    if final_coords.ndim != 3 or final_coords.shape[1:] != (7, 2):
        raise ValueError("final_coords must have shape (N, 7, 2)")

    ere_values = np.array(
        [
            compute_ere_1(heatmaps[i, :, :, TARGET_LANDMARK], final_coords[i, TARGET_LANDMARK])
            for i in range(len(heatmaps))
        ]
    )
    confidence_scores = np.array(
        [confidence_from_heatmap(heatmaps[i, :, :, TARGET_LANDMARK]) for i in range(len(heatmaps))]
    )
    predicted_coords = np.array(
        [
            np.unravel_index(
                np.argmax(heatmaps[i, :, :, TARGET_LANDMARK]),
                heatmaps[i, :, :, TARGET_LANDMARK].shape,
            )[::-1]
            for i in range(len(heatmaps))
        ],
        dtype=float,
    )
    l2_pixel_errors = np.linalg.norm(
        predicted_coords - final_coords[:, TARGET_LANDMARK], axis=1
    )
    rho, p_value = baseline_spearman(confidence_scores, l2_pixel_errors)

    print(f"Landmark 1 ERE mean: {ere_values.mean():.4f} px")
    print(f"Confidence/error Spearman rho: {rho:.4f} (p={p_value:.4g})")


if __name__ == "__main__":
    main()

