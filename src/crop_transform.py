"""Recover the full-image -> 64-px heatmap transform of an eye crop."""

from __future__ import annotations

import numpy as np


def refined_peaks(heatmaps: np.ndarray, radius: int = 1) -> np.ndarray:
    """Return ``(K, 2)`` sub-pixel (x, y) peaks: the value-weighted centroid around each channel's argmax."""
    values = np.asarray(heatmaps, dtype=float)
    if values.ndim != 3:
        raise ValueError(f"heatmaps must have shape (H, W, K); got {values.shape}")
    height, width, channels = values.shape
    peaks = np.empty((channels, 2), dtype=float)
    for channel in range(channels):
        plane = values[:, :, channel]
        y, x = np.unravel_index(np.argmax(plane), plane.shape)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        window = plane[y0:y1, x0:x1]
        if window.sum() <= 0:
            peaks[channel] = (x, y)
            continue
        y_grid, x_grid = np.mgrid[y0:y1, x0:x1]
        peaks[channel] = ((window * x_grid).sum() / window.sum(), (window * y_grid).sum() / window.sum())
    return peaks


def fit_similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares similarity (scale, rotation, translation) mapping ``source`` onto ``target``.

    Returns a ``(2, 3)`` matrix ``M`` such that ``target ~= source @ M[:, :2].T + M[:, 2]``.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or len(source) < 2:
        raise ValueError(f"need matching (N>=2, 2) point sets; got {source.shape} and {target.shape}")
    count = len(source)
    design = np.zeros((2 * count, 4))
    design[0::2] = np.column_stack([source[:, 0], -source[:, 1], np.ones(count), np.zeros(count)])
    design[1::2] = np.column_stack([source[:, 1], source[:, 0], np.zeros(count), np.ones(count)])
    a, b, tx, ty = np.linalg.lstsq(design, target.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a ``(2, 3)`` transform to ``(N, 2)`` points."""
    points = np.asarray(points, dtype=float)
    return points @ np.asarray(matrix)[:, :2].T + np.asarray(matrix)[:, 2]


def transform_rmse(matrix: np.ndarray, source: np.ndarray, target: np.ndarray) -> float:
    """Root-mean-square point residual of ``matrix`` in ``target`` units."""
    residual = apply_transform(matrix, source) - np.asarray(target, dtype=float)
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
