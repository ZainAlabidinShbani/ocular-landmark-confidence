"""Local shape and multimodality descriptors for a detector heatmap channel."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.optimize import least_squares
from scipy.special import logsumexp

from .crop_transform import refined_peaks
from .heatmap_moments import heatmap_moments

RADII = (1.5, 3.0, 5.0)
REGIMES = ("dominant_single", "nearby_competing", "distant_competing", "diffuse_map")
EPS = 1e-12
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def radial_masses(probabilities: np.ndarray, mode: np.ndarray) -> dict[str, float]:
    """Sum spatial-softmax probability at cell centers within each radius."""
    y, x = np.indices(probabilities.shape)
    distance_sq = (x - mode[0]) ** 2 + (y - mode[1]) ** 2
    return {
        f"radial_mass_{radius:g}": float(np.clip(probabilities[distance_sq <= radius**2].sum(), 0, 1))
        for radius in RADII
    }


def _gaussian_log_shape(params: np.ndarray, xy: np.ndarray) -> np.ndarray:
    _, cx, cy, l11, l21, l22 = params
    x, y = (xy - [cx, cy]).T
    return -0.5 * ((l11 * x + l21 * y) ** 2 + (l22 * y) ** 2)


def local_gaussian_fit(heatmap: np.ndarray, peak_yx: tuple[int, int],
                       mode: np.ndarray) -> dict[str, float | str]:
    """Fit activation by least squares on a clipped 11×11 window.

    The precision uses a Cholesky factor. An isotropic ridge in the objective
    stabilizes the fit. Degenerate patches use a finite local moment estimate.
    """
    py, px = peak_yx
    y0, y1 = max(0, py - 5), py + 6
    x0, x1 = max(0, px - 5), px + 6
    patch = heatmap[y0:y1, x0:x1]
    y, x = np.indices(patch.shape, dtype=float)
    xy = np.column_stack((x.ravel() + x0, y.ravel() + y0)) - mode
    activation = patch.ravel()
    total = activation.sum()
    mass = activation / total if total > 0 else np.full(activation.size, 1 / activation.size)
    start = np.array([activation.max(), 0, 0, 0.6, 0, 0.6])
    ridge = np.sqrt(1e-6)

    def residual(params: np.ndarray) -> np.ndarray:
        fitted = params[0] * np.exp(_gaussian_log_shape(params, xy))
        return np.r_[fitted - activation, ridge * params[1:]]

    status = "moments_fallback"
    if np.ptp(activation) > EPS and np.count_nonzero(activation) >= 6 and min(patch.shape) >= 3:
        fit = least_squares(
            residual, start, max_nfev=100,
            bounds=([0, -5, -5, 0.01, -8, 0.01], [2, 5, 5, 8, 8, 8]),
        )
        if fit.success:
            _, _, _, l11, l21, l22 = fit.x
            factor = np.array([[l11, 0], [l21, l22]])
            covariance = np.linalg.inv(factor @ factor.T)
            log_shape = _gaussian_log_shape(fit.x, xy)
            status = "fitted"
    if status == "moments_fallback":
        centered = xy - mass @ xy
        covariance = (centered.T * mass) @ centered + 1e-3 * np.eye(2)
        log_shape = -0.5 * np.sum(centered * np.linalg.solve(covariance, centered.T).T, axis=1)

    eigenvalues, vectors = np.linalg.eigh(covariance)
    minor, major = eigenvalues
    axis = vectors[:, -1]
    theta = float(np.arctan2(axis[1], axis[0]) % np.pi) if major - minor > EPS else 0.0
    log_fitted = log_shape - logsumexp(log_shape)
    support = mass > 0
    kl = mass[support] @ (np.log(mass[support]) - log_fitted[support])
    return {
        "gaussian_status": status,
        "gaussian_lambda1": float(major),
        "gaussian_lambda2": float(minor),
        "gaussian_anisotropy": float(major / (minor + EPS)),
        "gaussian_theta_rad": theta,
        "gaussian_mse": float(np.mean((mass - np.exp(log_fitted)) ** 2)),
        "gaussian_kl": float(max(0.0, kl)),
    }


def classify_regime(heatmap: np.ndarray, peak_yx: tuple[int, int],
                    entropy: float, ere: float) -> tuple[str, float, float]:
    """Return regime, credible secondary height ratio and separation in cells."""
    peak = float(heatmap[peak_yx])
    plateaus, _ = label(heatmap == peak, structure=CONNECTIVITY)
    if np.ptp(heatmap) <= EPS or np.count_nonzero(plateaus == plateaus[peak_yx]) > 16:
        return "diffuse_map", 0.0, 0.0

    local_maxima = heatmap == maximum_filter(heatmap, size=3, mode="nearest")
    competing = np.argwhere(local_maxima & (heatmap >= 0.7 * peak))
    heights = heatmap[tuple(competing.T)]
    for index in np.argsort(-heights, kind="stable"):
        secondary = tuple(competing[index])
        distance = float(np.linalg.norm(competing[index] - peak_yx))
        if distance < 2:
            continue
        # A distinct mode must be separated by a saddle below 90% of its height.
        islands, _ = label(heatmap >= 0.9 * heights[index], structure=CONNECTIVITY)
        if islands[secondary] != islands[peak_yx]:
            regime = "nearby_competing" if distance <= 8 else "distant_competing"
            return regime, float(heights[index] / peak), distance
    if entropy >= 0.95 * np.log(heatmap.size) and ere >= 0.25 * min(heatmap.shape):
        return "diffuse_map", 0.0, 0.0
    return "dominant_single", 0.0, 0.0


def describe_channel(heatmap: np.ndarray) -> dict[str, float | str]:
    """Describe a finite detector channel at the frozen beta=10, T=1."""
    values = np.asarray(heatmap, dtype=float)
    if values.shape != (64, 64) or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Expected a finite 64×64 heatmap channel in [0, 1]")
    peak_yx = np.unravel_index(values.argmax(), values.shape)
    mode = refined_peaks(values[:, :, None])[0]
    moments = heatmap_moments(values)
    regime, ratio, separation = classify_regime(values, peak_yx, moments["entropy"], moments["ere"])
    return {
        "mode_x": float(mode[0]),
        "mode_y": float(mode[1]),
        "energy": float(np.sum(values**2)),
        "peak_height": float(values[peak_yx]),
        "ere_px": moments["ere"],
        "entropy": moments["entropy"],
        "cov_lambda1": float(moments["eigenvalues"][0]),
        "cov_lambda2": float(moments["eigenvalues"][1]),
        "cov_anisotropy": moments["anisotropy"],
        "pdr": moments["pdr"],
        "imc_px": moments["imc"],
        "regime": regime,
        "competing_pdr": ratio,
        "competing_distance_px": separation,
        **radial_masses(moments["probabilities"], mode),
        **local_gaussian_fit(values, peak_yx, mode),
    }
