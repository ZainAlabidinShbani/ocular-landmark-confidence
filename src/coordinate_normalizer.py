"""Coordinate normalization using the intercanthal distance."""

from __future__ import annotations

import numpy as np

from .data_loader import EyeDataLoader


def normalize_coordinates(coords: np.ndarray) -> np.ndarray:
    """Normalize landmark coordinates by d_02 for each sample."""
    coords = np.asarray(coords, dtype=float)
    distances = EyeDataLoader.get_intercanthal_distance(coords)
    if np.any(np.asarray(distances) <= 0):
        raise ValueError("Intercanthal distance d_02 must be positive")
    if coords.ndim == 2:
        return (coords - coords[0]) / float(distances)
    return (coords - coords[:, :1, :]) / np.asarray(distances)[:, None, None]


def normalized_l2_error(predicted: np.ndarray, target: np.ndarray, coords: np.ndarray) -> float | np.ndarray:
    """Compute Euclidean error normalized by each sample's d_02."""
    predicted = np.asarray(predicted, dtype=float)
    target = np.asarray(target, dtype=float)
    distances = np.asarray(EyeDataLoader.get_intercanthal_distance(coords), dtype=float)
    if not np.all(np.isfinite(distances) & (distances > 0)):
        raise ValueError("Intercanthal distance d_02 must be finite and positive")
    error = np.linalg.norm(predicted - target, axis=-1)
    return error / distances
