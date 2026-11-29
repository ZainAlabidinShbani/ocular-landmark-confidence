"""Scale-invariant geometric and heatmap descriptors for open/closed eyes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .data_loader import EyeDataLoader, EyeSample
from .heatmap_moments import heatmap_moments

OPEN_CLOSED_SPLITS: tuple[str, str] = ("open", "closed")
TARGET_LANDMARK = 1
BETA = 10.0
TEMPERATURE = 1.0
EPSILON = 1e-12


def read_eye_state_prediction(sample: EyeSample) -> int:
    """Read the detector's rule-based eye state prediction (0 or 1) from ``*_eyes_states.txt``."""
    stem = sample.heatmap_path.stem
    state_path = sample.heatmap_path.parents[1] / "output" / f"{stem}_eyes_states.txt"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing eyes_states file: {state_path}")
    text = state_path.read_text(encoding="utf-8").strip()
    token = text.split(":", 1)[-1].strip().split()[0]
    value = int(float(token))
    if value not in (0, 1):
        raise ValueError(f"Unexpected eye state value {value!r} in {state_path}")
    return value


def compute_iris_radii(coords: np.ndarray) -> dict[str, float]:
    """Compute iris radius descriptors from 7-point ocular coordinates ``(7, 2)``.

    Uses landmark ``1`` (iris center) and ``3, 4, 5, 6`` (top, right, bottom, left
    of the iris bounding box).
    """
    pts = np.asarray(coords, dtype=float)
    if pts.shape != (7, 2):
        raise ValueError(f"coords must have shape (7, 2); got {pts.shape}")
    r_iris = float(np.mean(np.linalg.norm(pts[3:7] - pts[1], axis=1)))
    r_vertical = 0.5 * float(np.linalg.norm(pts[3] - pts[5]))
    r_horizontal = 0.5 * float(np.linalg.norm(pts[4] - pts[6]))
    return {
        "r_iris": r_iris,
        "r_iris_vertical": r_vertical,
        "r_iris_horizontal": r_horizontal,
    }


def compute_normalized_error(distance_px: float, scale_px: float) -> float:
    """Return scale-normalized error in percent: ``(distance_px / scale_px) * 100``."""
    if scale_px <= 0.0:
        raise ValueError(f"Normalization scale must be positive; got {scale_px}")
    return float((distance_px / scale_px) * 100.0)


def extract_open_closed_row(sample: EyeSample) -> dict[str, object]:
    """Extract geometric, heatmap-moment, and energy features for one open/closed eye."""
    if sample.split not in OPEN_CLOSED_SPLITS:
        raise ValueError(f"Only open/closed splits are permitted; got {sample.split!r}")
    if sample.heatmap.shape != EyeDataLoader.HEATMAP_SHAPE:
        raise ValueError(f"{sample.heatmap_path} violates heatmap contract: {sample.heatmap.shape}")
    if sample.final_coords.shape != EyeDataLoader.COORDINATE_SHAPE:
        raise ValueError(f"{sample.heatmap_path} violates coordinate contract: {sample.final_coords.shape}")

    coords = np.asarray(sample.final_coords, dtype=float)
    d_02 = float(EyeDataLoader.get_intercanthal_distance(coords))
    if d_02 <= 0.0:
        raise ValueError(f"Non-positive intercanthal distance d_02 in {sample.heatmap_path}")

    radii = compute_iris_radii(coords)
    r_iris = radii["r_iris"]
    if r_iris <= 0.0:
        raise ValueError(f"Non-positive iris radius r_iris in {sample.heatmap_path}")

    # Geometric center residual: distance between predicted iris center (1) and box center mean(3..6)
    iris_box_center = coords[3:7].mean(axis=0)
    d1_geom_px = float(np.linalg.norm(coords[TARGET_LANDMARK] - iris_box_center))

    # Heatmap moments for Landmark 1 + summary across all 7 channels
    moments_1 = heatmap_moments(
        sample.heatmap[:, :, TARGET_LANDMARK], beta=BETA, temperature=TEMPERATURE
    )
    mu1_hm = np.asarray(moments_1["mean"], dtype=float)
    d1_decode_px = float(np.linalg.norm(mu1_hm - coords[TARGET_LANDMARK]))
    ere_1_px = float(moments_1["ere"])

    all_moments = [
        heatmap_moments(sample.heatmap[:, :, ch], beta=BETA, temperature=TEMPERATURE)
        for ch in range(7)
    ]
    ere_mean_px = float(np.mean([float(m["ere"]) for m in all_moments]))
    entropy_mean = float(np.mean([float(m["entropy"]) for m in all_moments]))

    # Heatmap energy: sum of squared activations sum_{x,y} H(x,y)^2
    channel_energies = np.sum(np.asarray(sample.heatmap, dtype=float) ** 2, axis=(0, 1))
    heatmap_energy_1 = float(channel_energies[TARGET_LANDMARK])
    heatmap_energy_mean = float(np.mean(channel_energies))

    eye_state_gt = 1 if sample.split == "open" else 0
    eye_state_pred = read_eye_state_prediction(sample)

    coords_in_crop = bool(np.all((coords >= 0.0) & (coords <= 64.0)))

    return {
        "split": sample.split,
        "sample_id": sample.sample_id,
        "subject_id": sample.sample_id,
        "eye": sample.eye,
        "eye_state_gt": eye_state_gt,
        "eye_state_pred": eye_state_pred,
        "coords_in_crop_0_64": coords_in_crop,
        "iris_x": float(coords[TARGET_LANDMARK, 0]),
        "iris_y": float(coords[TARGET_LANDMARK, 1]),
        "conf_1": float(sample.confidence_scores[TARGET_LANDMARK]),
        "conf_mean": float(np.mean(sample.confidence_scores)),
        "r_iris": r_iris,
        "r_iris_vertical": radii["r_iris_vertical"],
        "r_iris_horizontal": radii["r_iris_horizontal"],
        "d_02": d_02,
        "r_iris_over_d02": float(r_iris / d_02),
        "r_vert_over_d02": float(radii["r_iris_vertical"] / d_02),
        "r_horiz_over_d02": float(radii["r_iris_horizontal"] / d_02),
        "r_vert_over_r_horiz": float(
            radii["r_iris_vertical"] / (radii["r_iris_horizontal"] + EPSILON)
        ),
        "d1_geom_px": d1_geom_px,
        "d1_decode_px": d1_decode_px,
        "ere_1_px": ere_1_px,
        "ere_mean_px": ere_mean_px,
        "err_geom_r_iris_pct": compute_normalized_error(d1_geom_px, r_iris),
        "err_geom_d02_pct": compute_normalized_error(d1_geom_px, d_02),
        "err_decode_r_iris_pct": compute_normalized_error(d1_decode_px, r_iris),
        "err_decode_d02_pct": compute_normalized_error(d1_decode_px, d_02),
        "err_ere_r_iris_pct": compute_normalized_error(ere_1_px, r_iris),
        "err_ere_d02_pct": compute_normalized_error(ere_1_px, d_02),
        "entropy_1": float(moments_1["entropy"]),
        "entropy_mean": entropy_mean,
        "anisotropy_1": float(moments_1["anisotropy"]),
        "pdr_1": float(moments_1["pdr"]),
        "imc_1": float(moments_1["imc"]),
        "heatmap_energy_1": heatmap_energy_1,
        "heatmap_energy_mean": heatmap_energy_mean,
    }


def load_open_closed_samples(data_dir: str | Path = "data/raw/iris_confidence") -> Iterable[EyeSample]:
    """Yield exclusively samples from ``open/`` and ``closed/`` (never ``ffhq/``)."""
    loader = EyeDataLoader(data_dir)
    for sample in loader.iter_samples(splits=OPEN_CLOSED_SPLITS):
        if sample.split not in OPEN_CLOSED_SPLITS:
            raise AssertionError(f"Unexpected split loaded: {sample.split}")
        yield sample

