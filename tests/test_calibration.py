from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.calibration import (
    bilinear_targets, exceedance_probability, face_conformal_quantile,
    fit_temperature, fixed_center_ere, frozen_roles, spatial_nll,
)
from src.heatmap_moments import expected_coordinates, spatial_softmax


def test_temperature_reduces_nll_without_moving_argmax_or_frozen_center():
    heatmaps = np.zeros((4, 8, 8))
    heatmaps[:, 2, 4] = 0.6
    heatmaps[:, 2, 5] = 0.42
    truth = np.tile([4.1, 2.0], (len(heatmaps), 1))
    fixed_centers = np.array([expected_coordinates(m) for m in heatmaps])
    saved = fixed_centers.copy()
    temperature = fit_temperature(heatmaps, truth)
    assert temperature > 0
    assert spatial_nll(heatmaps, truth, temperature).mean() < spatial_nll(heatmaps, truth, 1.0).mean()
    assert np.argmax(spatial_softmax(heatmaps[0], temperature=temperature)) == np.argmax(heatmaps[0])
    assert not np.allclose(fixed_center_ere(heatmaps, fixed_centers, 1),
                           fixed_center_ere(heatmaps, fixed_centers, temperature))
    np.testing.assert_array_equal(saved, fixed_centers)


def test_bilinear_targets_at_edges():
    indices, weights = bilinear_targets(np.array([[7., 7.], [1.5, 2.5]]), (8, 8))
    np.testing.assert_array_equal(indices[0], 63)
    np.testing.assert_allclose(weights, [[1, 0, 0, 0], [.25, .25, .25, .25]])
    with pytest.raises(ValueError, match="outside"):
        bilinear_targets(np.array([[8., 4.]]), (8, 8))


def test_frozen_role_validation_rejects_face_overlap():
    cohort = pd.DataFrame([
        {"face_id": str(i), "eye": eye, "outer_test_fold": i+1, "outer_1_role": role}
        for i, role in enumerate(["test", "fit", "fit", "validation", "calibration"])
        for eye in ["left", "right"]
    ])
    masks = frozen_roles(cohort, 1)
    groups = [set(cohort.loc[mask, "face_id"]) for mask in masks.values()]
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(groups, 2))
    cohort.loc[2, "outer_1_role"] = "calibration"
    with pytest.raises(ValueError, match="split a face"):
        frozen_roles(cohort, 1)


def test_conformal_uses_face_maxima_and_unbounded_rank():
    scores = np.ravel(np.column_stack([np.arange(12.0), np.arange(12.0) + 1]))
    faces = np.repeat(np.arange(12), 2)
    assert face_conformal_quantile(scores, faces, .10) == (12.0, 12, 12)
    assert face_conformal_quantile(scores, faces, .05) == (np.inf, 13, 12)


def test_finite_sample_face_coverage_by_exchangeable_ranks():
    # Exhaust all possible held-out ranks of 13 exchangeable face maxima.
    maxima = np.arange(13.0)
    covered = []
    for held_out in range(13):
        cal = np.delete(maxima, held_out)
        q, _, _ = face_conformal_quantile(cal, np.arange(12), .10)
        covered.append(maxima[held_out] <= q)
    assert np.mean(covered) == pytest.approx(12/13)


def test_logistic_one_class_uses_prevalence():
    scores = np.arange(5.)
    np.testing.assert_array_equal(exceedance_probability(scores, np.zeros(5, dtype=bool), scores), 0)
