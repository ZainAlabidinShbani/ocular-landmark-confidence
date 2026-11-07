"""Data loading and validation helpers for ocular landmark experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class EyeDataLoader:
    """Validate eye landmark tensors and provide geometric utilities."""

    HEATMAP_SHAPE = (64, 64, 7)
    COORDINATE_SHAPE = (7, 2)

    def __init__(self, data_dir: str | Path = "data/raw/iris_confidence") -> None:
        self.data_dir = Path(data_dir)

    @classmethod
    def validate_shapes(
        cls, heatmaps: np.ndarray, final_coords: np.ndarray
    ) -> None:
        """Raise ValueError when the supplied tensors do not match the baseline schema."""
        if heatmaps.ndim != 4 or tuple(heatmaps.shape[1:]) != cls.HEATMAP_SHAPE:
            raise ValueError(
                f"heatmaps must have shape (N, 64, 64, 7); got {heatmaps.shape}"
            )
        if final_coords.ndim != 3 or tuple(final_coords.shape[1:]) != cls.COORDINATE_SHAPE:
            raise ValueError(
                f"final_coords must have shape (N, 7, 2); got {final_coords.shape}"
            )
        if heatmaps.shape[0] != final_coords.shape[0]:
            raise ValueError(
                "heatmaps and final_coords must contain the same number of samples"
            )

    @staticmethod
    def get_intercanthal_distance(coords: np.ndarray) -> float | np.ndarray:
        """Return d_02, the Euclidean distance between landmarks 0 and 2.

        Accepts one coordinate array with shape ``(7, 2)`` or a batch with
        shape ``(N, 7, 2)``.
        """
        coords = np.asarray(coords, dtype=float)
        if coords.ndim == 2 and coords.shape == (7, 2):
            return float(np.linalg.norm(coords[0] - coords[2]))
        if coords.ndim == 3 and coords.shape[1:] == (7, 2):
            return np.linalg.norm(coords[:, 0] - coords[:, 2], axis=1)
        raise ValueError(f"coords must have shape (7, 2) or (N, 7, 2); got {coords.shape}")

    def load_npz(self, path: str | Path) -> dict[str, Any]:
        """Load a NumPy archive and validate its ``heatmaps`` and ``final_coords`` arrays."""
        archive_path = self.data_dir / path if not Path(path).is_absolute() else Path(path)
        with np.load(archive_path) as archive:
            required = {"heatmaps", "final_coords"}
            missing = required.difference(archive.files)
            if missing:
                raise KeyError(f"Archive is missing required arrays: {sorted(missing)}")
            data = {name: archive[name] for name in archive.files}
        self.validate_shapes(data["heatmaps"], data["final_coords"])
        return data

