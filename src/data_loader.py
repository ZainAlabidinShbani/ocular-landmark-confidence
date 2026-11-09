"""Data loading and validation helpers for ocular landmark experiments."""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterator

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

    def iter_samples(self, splits: tuple[str, ...] = ("open", "closed", "ffhq")) -> Iterator["EyeSample"]:
        """Yield every available eye from flat and bucketed split directories."""
        for split in splits:
            split_dir = self.data_dir / split
            for heatmap_path in sorted((split_dir / "heatmaps").rglob("*.npy")):
                relative = heatmap_path.relative_to(split_dir / "heatmaps")
                output_dir = split_dir / "output" / relative.parent
                stem = relative.stem
                if split == "ffhq":
                    # One output file per face holds both eyes; the heatmap stem carries the eye.
                    sample_id = stem.rsplit("_", 1)[0]
                    output_stem = sample_id
                    image_stem = stem
                    eye = "left" if stem.endswith("_left") else "right"
                else:
                    output_stem = stem
                    image_stem = stem
                    eye = stem.rsplit("_", 1)[-1]
                    sample_id = stem.rsplit("_", 1)[0]
                coords_path = output_dir / f"{output_stem}_final_coords.npy"
                confidence_path = output_dir / f"{output_stem}_confidence_scores.txt"
                if not coords_path.exists() or not confidence_path.exists():
                    continue
                coords = np.asarray(np.load(coords_path, allow_pickle=True), dtype=float)
                if coords.ndim == 3 and coords.shape[0] == 1:
                    coords = coords[0]
                elif split == "ffhq" and coords.ndim == 3 and coords.shape[0] == 2:
                    coords = coords[0 if eye == "left" else 1]
                if coords.ndim != 2 or coords.shape != self.COORDINATE_SHAPE:
                    continue
                confidence = _read_confidence(confidence_path, eye)
                if confidence.shape != (7,):
                    continue
                yield EyeSample(
                    split=split, sample_id=sample_id, eye=eye,
                    heatmap_path=heatmap_path, image_path=split_dir / "crop" / relative.parent / f"{image_stem}.png",
                    heatmap=np.asarray(np.load(heatmap_path), dtype=np.float32),
                    final_coords=coords, confidence_scores=confidence,
                )


@dataclass(frozen=True)
class EyeSample:
    split: str
    sample_id: str
    eye: str
    heatmap_path: Path
    image_path: Path
    heatmap: np.ndarray
    final_coords: np.ndarray
    confidence_scores: np.ndarray


def _read_confidence(path: Path, eye: str) -> np.ndarray:
    text = path.read_text(encoding="utf-8").strip()
    if "left:" in text or "right:" in text:
        for line in text.splitlines():
            prefix, payload = line.split(":", 1)
            if prefix.strip() == eye:
                return np.asarray([float(value) for value in payload.split()], dtype=float)
        return np.array([], dtype=float)
    values = text.split(":", 1)[-1].replace(",", " ").split()
    return np.asarray([float(value) for value in values], dtype=float)
