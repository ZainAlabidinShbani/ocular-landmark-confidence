"""Landmark heatmap calibration and face-level split conformal utilities."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TEMPERATURE_BOUNDS = (0.05, 20.0)
ROLES = ("fit", "validation", "calibration", "test")


def frozen_roles(cohort: pd.DataFrame, fold: int) -> dict[str, np.ndarray]:
    """Return row masks and reject any conflicting nested or outer assignment."""
    columns = ["face_id", "eye", "outer_test_fold", f"outer_{fold}_role"]
    if cohort[columns].isna().any().any() or cohort.duplicated(["face_id", "eye"]).any():
        raise ValueError("Missing assignment or duplicate eye in frozen cohort")
    if set(cohort.outer_test_fold) != set(range(1, 6)):
        raise ValueError("Expected five frozen outer test folds")
    role = cohort[columns[-1]]
    if set(role) != set(ROLES) or not role.eq("test").equals(cohort.outer_test_fold.eq(fold)):
        raise ValueError("Invalid nested roles or inconsistent outer test assignment")
    if not cohort.groupby("face_id")[columns[2:]].nunique().eq(1).all().all():
        raise ValueError("Frozen assignments split a face across roles")
    return {name: role.eq(name).to_numpy() for name in ROLES}


def bilinear_targets(points: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Represent subpixel (x, y) annotations on the four neighboring grid cells."""
    h, w = shape
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points > [w - 1, h - 1])):
        raise ValueError("Landmark annotation lies outside the heatmap grid")
    x, y = points.T
    left, top = np.floor(points).astype(int).T
    right, bottom = np.minimum(left + 1, w - 1), np.minimum(top + 1, h - 1)
    dx, dy = x - left, y - top
    indices = np.column_stack([top*w + left, top*w + right, bottom*w + left, bottom*w + right])
    weights = np.column_stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy])
    return indices, weights


def spatial_nll(heatmaps: np.ndarray, points: np.ndarray, temperature: float) -> np.ndarray:
    """Cross-entropy in nats against each bilinear annotation target."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    indices, weights = bilinear_targets(points, heatmaps.shape[1:])
    logits = 10.0 * heatmaps.reshape(len(heatmaps), -1).astype(float) / temperature
    target_logits = np.take_along_axis(logits, indices, axis=1)
    return logsumexp(logits, axis=1) - (weights * target_logits).sum(axis=1)


def fit_temperature(heatmaps: np.ndarray, points: np.ndarray) -> float:
    """Minimize spatial NLL on caller-supplied development rows, in inverse T."""
    result = minimize_scalar(
        lambda inverse_t: spatial_nll(heatmaps, points, 1 / inverse_t).mean(),
        bounds=tuple(1 / t for t in reversed(TEMPERATURE_BOUNDS)),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Spatial temperature fit failed: {result.message}")
    return float(1 / result.x)


def fixed_center_ere(heatmaps: np.ndarray, centers: np.ndarray, temperature: float) -> np.ndarray:
    """Compute temperature-scaled ERE about the original predicted coordinates."""
    y, x = np.indices(heatmaps.shape[1:])
    logits = 10.0 * heatmaps.astype(float) / temperature
    probability = np.exp(logits - logsumexp(logits, axis=(1, 2), keepdims=True))
    cx, cy = centers[:, :, None, None].transpose(1, 0, 2, 3)
    return (probability * np.hypot(x - cx, y - cy)).sum(axis=(1, 2))


def expected_error(train_score: np.ndarray, error: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Fit a nondecreasing score-to-error map with clamped extrapolation."""
    return IsotonicRegression(out_of_bounds="clip").fit(train_score, error).predict(score)


def exceedance_probability(train_score: np.ndarray, event: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Fit logistic calibration or return the exact one-class development rate."""
    if np.unique(event).size == 1:
        return np.full(len(score), event.mean(), dtype=float)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train_score[:, None], event)
    return model.predict_proba(score[:, None])[:, 1]


def quantile_bin_radius(train_score: np.ndarray, error: np.ndarray, score: np.ndarray,
                        alpha: float) -> np.ndarray:
    """Development-only empirical error quantiles in score tertiles."""
    cuts = np.unique(np.quantile(train_score, [1/3, 2/3]))
    cuts = cuts[(cuts > train_score.min()) & (cuts < train_score.max())]
    train_bins = np.searchsorted(cuts, train_score, side="left")
    radii = [np.quantile(error[train_bins == i], 1-alpha, method="higher")
             if np.any(train_bins == i) else np.quantile(error, 1-alpha, method="higher")
             for i in range(len(cuts)+1)]
    return np.asarray(radii)[np.searchsorted(cuts, score, side="left")]


def face_conformal_quantile(scores: np.ndarray, faces: np.ndarray, alpha: float) -> tuple[float, int, int]:
    """Use one maximum score per face and the finite-sample corrected rank."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if len(scores) == 0 or len(scores) != len(faces) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Expected nonempty, finite nonnegative calibration scores and matching faces")
    if pd.isna(faces).any():
        raise ValueError("Missing calibration face ID")
    maxima = pd.Series(scores).groupby(faces).max().to_numpy()
    rank = math.ceil((len(maxima) + 1) * (1 - alpha))
    q = float(np.partition(maxima, rank-1)[rank-1]) if rank <= len(maxima) else np.inf
    return q, rank, len(maxima)


def reliability_bins(event: np.ndarray, probability: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Equal-width reliability bins, omitting empty bins and including probability 1."""
    edges = np.linspace(0, 1, bins+1)
    index = np.searchsorted(edges[1:-1], probability, side="right")
    rows = pd.DataFrame({"bin": index, "event": event, "probability": probability})
    return rows.groupby("bin").agg(n=("event", "size"), observed=("event", "mean"),
                                    predicted=("probability", "mean")).reset_index()
