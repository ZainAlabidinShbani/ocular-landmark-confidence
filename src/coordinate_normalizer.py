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
        return coords / float(distances)
    return coords / np.asarray(distances)[:, None, None]

