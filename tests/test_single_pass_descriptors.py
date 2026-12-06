"""Controlled heatmaps and evaluation invariants for Task 3."""

from importlib import import_module

import numpy as np
import pytest

from src.heatmap_moments import spatial_softmax
from src.single_pass_descriptors import describe_channel, radial_masses

benchmark = import_module("scripts.05_single_pass_multimodal_benchmark")


@pytest.mark.parametrize("regime", benchmark.controlled_maps())
def test_controlled_regimes_and_radial_mass(regime):
    heatmap = benchmark.controlled_maps()[regime]
    d = describe_channel(heatmap)
    assert d["regime"] == regime
    assert 0 <= d["radial_mass_1.5"] <= d["radial_mass_3"] <= d["radial_mass_5"] <= 1
    if regime == "nearby_competing":
        assert d["competing_distance_px"] == 6
    if regime == "distant_competing":
        assert d["competing_distance_px"] == 22


def test_radial_mass_sums_exact_cells_at_crop_boundary():
    uniform = spatial_softmax(np.ones((64, 64)))
    assert radial_masses(uniform, np.array([0, 0]))["radial_mass_1.5"] == pytest.approx(4 / 4096)


@pytest.mark.parametrize("center", [(31.3, 31.7), (0.25, 1.1)])
def test_anisotropic_gaussian_recovery_including_clipped_window(center):
    y, x = np.indices((64, 64))
    theta = 0.55
    dx, dy = x - center[0], y - center[1]
    u = np.cos(theta) * dx + np.sin(theta) * dy
    v = -np.sin(theta) * dx + np.cos(theta) * dy
    heatmap = np.exp(-0.5 * ((u / 2.3) ** 2 + v**2))
    d = describe_channel(heatmap)
    assert d["gaussian_status"] == "fitted"
    assert d["gaussian_lambda1"] == pytest.approx(2.3**2, rel=1e-3)
    assert d["gaussian_lambda2"] == pytest.approx(1.0, rel=1e-3)
    assert d["gaussian_anisotropy"] == pytest.approx(2.3**2, rel=1e-3)
    assert d["gaussian_theta_rad"] == pytest.approx(theta, abs=1e-3)
    assert d["gaussian_mse"] < 1e-10
    assert d["gaussian_kl"] < 1e-6


def test_zero_map_has_finite_fallback():
    d = describe_channel(np.zeros((64, 64)))
    assert d["regime"] == "diffuse_map"
    assert d["gaussian_status"] == "moments_fallback"
    assert d["gaussian_lambda2"] > 0
    assert d["gaussian_mse"] >= 0
    assert d["gaussian_kl"] >= 0


def test_ause_uses_uncertainty_order_and_averages_ties():
    error = np.array([2.0, 1.0, 9.0])
    assert benchmark.association(error, error)["ause"] == pytest.approx(0)
    score = np.array([1.0, 1.0, 3.0])
    forward = benchmark.association(score, error)
    assert forward["ause"] == pytest.approx(1 / 6)
    assert forward == pytest.approx(benchmark.association(score[::-1], error[::-1]))
