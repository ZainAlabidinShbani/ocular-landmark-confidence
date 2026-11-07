"""Spatial moments and softmax utilities for landmark heatmaps."""

from __future__ import annotations

import numpy as np


def spatial_softmax(
    heatmap: np.ndarray, beta: float = 10.0, temperature: float = 1.0
) -> np.ndarray:
    """Convert a 2-D heatmap into a numerically stable spatial probability map."""
    values = np.asarray(heatmap, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"heatmap must have shape (H, W); got {values.shape}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    shifted = beta * values / temperature
    shifted = shifted - np.max(shifted)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def expected_coordinates(
    heatmap: np.ndarray, beta: float = 10.0, temperature: float = 1.0
) -> np.ndarray:
    """Compute the expected (x, y) pixel coordinate from a heatmap."""
    probabilities = spatial_softmax(heatmap, beta=beta, temperature=temperature)
    height, width = probabilities.shape
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    return np.array(
        [(probabilities * x_grid).sum(), (probabilities * y_grid).sum()],
        dtype=float,
    )


def expected_radial_error(
    heatmap: np.ndarray, target: np.ndarray | None = None,
    beta: float = 10.0, temperature: float = 1.0,
) -> float:
    """Compute ERE around the heatmap mean (or an explicitly supplied target)."""
    probabilities = spatial_softmax(heatmap, beta=beta, temperature=temperature)
    if target is None:
        target = expected_coordinates(heatmap, beta=beta, temperature=temperature)
    target = np.asarray(target, dtype=float)
    if target.shape != (2,):
        raise ValueError(f"target must have shape (2,); got {target.shape}")
    height, width = probabilities.shape
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    distances = np.sqrt((x_grid - target[0]) ** 2 + (y_grid - target[1]) ** 2)
    return float((probabilities * distances).sum())


def heatmap_moments(
    heatmap: np.ndarray, beta: float = 10.0, temperature: float = 1.0,
    epsilon: float = 1e-12,
) -> dict[str, np.ndarray | float]:
    """Return Landmark 1's probabilistic moments and uncertainty descriptors."""
    values = np.asarray(heatmap, dtype=float)
    probabilities = spatial_softmax(values, beta=beta, temperature=temperature)
    height, width = probabilities.shape
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    mean = np.array(
        [(probabilities * x_grid).sum(), (probabilities * y_grid).sum()],
        dtype=float,
    )
    centered = np.stack((x_grid - mean[0], y_grid - mean[1]), axis=-1)
    covariance = np.einsum("yx,yxk,yxl->kl", probabilities, centered, centered)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    eigenvalues = np.maximum(eigenvalues, epsilon)
    entropy = float(max(0.0, -np.sum(probabilities * np.log(probabilities + epsilon))))
    ere = expected_radial_error(
        values, mean, beta=beta, temperature=temperature
    )
    peaks = top_nms_peaks(values, count=3)
    masses = np.array([peak[2] for peak in peaks], dtype=float)
    if len(masses) < 3:
        masses = np.pad(masses, (0, 3 - len(masses)), constant_values=0.0)
    pdr = float(masses[1] / (masses[0] + epsilon))
    imc = float(pdr * np.linalg.norm(np.asarray(peaks[0][:2]) - np.asarray(peaks[1][:2])))
    return {
        "mean": mean,
        "ere": float(ere),
        "entropy": entropy,
        "covariance": covariance,
        "eigenvalues": eigenvalues,
        "anisotropy": float(eigenvalues[0] / (eigenvalues[1] + epsilon)),
        "peaks": peaks,
        "pdr": pdr,
        "imc": imc,
        "probabilities": probabilities,
    }


def top_nms_peaks(
    heatmap: np.ndarray, count: int = 3, radius: int = 5
) -> list[tuple[int, int, float]]:
    """Return top ``count`` spatially separated (x, y, value) NMS peaks."""
    values = np.asarray(heatmap, dtype=float)
    if values.ndim != 2 or count < 1 or radius < 0:
        raise ValueError("heatmap must be 2-D, count positive, and radius non-negative")
    order = np.argsort(values.ravel())[::-1]
    selected: list[tuple[int, int, float]] = []
    for flat_index in order:
        y, x = np.unravel_index(flat_index, values.shape)
        if all((x - px) ** 2 + (y - py) ** 2 > radius ** 2 for px, py, _ in selected):
            selected.append((int(x), int(y), float(values[y, x])))
            if len(selected) == count:
                break
    if len(selected) < count:
        selected_coords = {(x, y) for x, y, _ in selected}
        for flat_index in order:
            y, x = np.unravel_index(flat_index, values.shape)
            if (int(x), int(y)) not in selected_coords:
                selected.append((int(x), int(y), float(values[y, x])))
                selected_coords.add((int(x), int(y)))
                if len(selected) == count:
                    break
    return selected
