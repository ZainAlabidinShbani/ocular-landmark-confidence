"""Spatial moments and softmax utilities for landmark heatmaps."""

from __future__ import annotations

import numpy as np


def spatial_softmax(heatmap: np.ndarray) -> np.ndarray:
    """Convert a 2-D heatmap into a numerically stable spatial probability map."""
    values = np.asarray(heatmap, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"heatmap must have shape (H, W); got {values.shape}")
    shifted = values - np.max(values)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def expected_coordinates(heatmap: np.ndarray) -> np.ndarray:
    """Compute the expected (x, y) pixel coordinate from a heatmap."""
    probabilities = spatial_softmax(heatmap)
    height, width = probabilities.shape
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    return np.array(
        [(probabilities * x_grid).sum(), (probabilities * y_grid).sum()],
        dtype=float,
    )


def expected_radial_error(
    heatmap: np.ndarray, target: np.ndarray
) -> float:
    """Compute ERE as the expected pixel distance to a target coordinate."""
    probabilities = spatial_softmax(heatmap)
    target = np.asarray(target, dtype=float)
    if target.shape != (2,):
        raise ValueError(f"target must have shape (2,); got {target.shape}")
    height, width = probabilities.shape
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    distances = np.sqrt((x_grid - target[0]) ** 2 + (y_grid - target[1]) ** 2)
    return float((probabilities * distances).sum())

