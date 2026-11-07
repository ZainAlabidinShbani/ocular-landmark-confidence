import numpy as np

from src.coordinate_normalizer import normalize_coordinates
from src.data_loader import EyeDataLoader
from src.heatmap_moments import expected_coordinates, expected_radial_error, heatmap_moments


def test_contract_shapes():
    heatmaps = np.zeros((3, 64, 64, 7), dtype=np.float32)
    coords = np.zeros((3, 7, 2), dtype=np.float32)
    EyeDataLoader.validate_shapes(heatmaps, coords)


def test_intercanthal_normalization_is_scale_and_translation_invariant():
    coords = np.array([[0, 0], [3, 4], [10, 0], [2, 1], [4, 2], [6, 3], [8, 4]], dtype=float)
    transformed = coords * 3.5 + np.array([11.0, -7.0])
    np.testing.assert_allclose(normalize_coordinates(coords), normalize_coordinates(transformed))


def test_heatmap_moments():
    heatmap = np.zeros((5, 5), dtype=float)
    heatmap[2, 3] = 10.0
    mean = expected_coordinates(heatmap)
    assert np.allclose(mean, [3.0, 2.0], atol=1e-5)
    assert expected_radial_error(heatmap, mean) < 1e-3
    moments = heatmap_moments(heatmap)
    assert moments["entropy"] >= 0
    eigenvalues = np.asarray(moments["eigenvalues"])
    assert eigenvalues.shape == (2,)
    assert eigenvalues[0] >= eigenvalues[1] > 0
