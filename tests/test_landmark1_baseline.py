import importlib.util
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.coordinate_normalizer import normalize_coordinates, normalized_l2_error
from src.crop_transform import apply_transform, fit_similarity, refined_peaks, transform_rmse
from src.data_loader import EyeDataLoader, EyeSample
from src.heatmap_moments import expected_coordinates, expected_radial_error, heatmap_moments, spatial_softmax

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline", PROJECT_ROOT / "scripts" / "01_baseline_landmark1.py")
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)
ffhq_audit = import_module("scripts.06_ffhq_landmark1_audit")

COORDS = np.array([[0, 0], [3, 4], [10, 0], [2, 1], [4, 2], [6, 3], [8, 4]], dtype=float)


def _similarity(points: np.ndarray, scale: float, angle: float, shift: np.ndarray) -> np.ndarray:
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return scale * points @ rotation.T + shift


def _delta_heatmap(points: list[tuple[int, int]], size: int = 64, peak: float = 10.0) -> np.ndarray:
    heatmap = np.zeros((size, size), dtype=float)
    for x, y in points:
        heatmap[y, x] = peak
    return heatmap


# --- tensor contracts -------------------------------------------------------


def test_ffhq_audit_side_mapping_uses_avatar_side_and_canthus_order():
    left = COORDS + [100, 25]
    right = COORDS + [20, 25]
    detector = np.stack([left, right])
    left_box = np.array([[101, 27], [106, 34]])
    right_box = left_box - [80, 0]
    checks = ffhq_audit.side_checks(left[:3], detector, "left", left_box, right_box, right[:3])
    assert all(checks.values())
    swapped = ffhq_audit.side_checks(left[[2, 1, 0]], detector, "left", left_box, right_box, right[:3])
    assert not swapped["canthus_order_matches"]
    wrong_eye = ffhq_audit.side_checks(left[:3], detector, "right", right_box, left_box, right[:3])
    assert not wrong_eye["detector_side_matches"]
    assert not wrong_eye["box_side_matches"]


def test_ffhq_outer_and_nested_roles_are_face_disjoint_and_deterministic():
    cohort = pd.DataFrame(
        [(f"{face:03d}", eye) for face in range(17) for eye in ("left", "right")],
        columns=["face_id", "eye"],
    )
    frozen = ffhq_audit.freeze_folds(cohort)
    pd.testing.assert_frame_equal(frozen, ffhq_audit.freeze_folds(cohort.iloc[::-1]))
    for fold in range(1, 6):
        role = frozen[f"outer_{fold}_role"]
        assert set(role) == {"fit", "validation", "calibration", "test"}
        assert frozen.groupby("face_id")[role.name].nunique().eq(1).all()
        assert (role.eq("test") == frozen["outer_test_fold"].eq(fold)).all()


def test_ffhq_audit_nme_is_invariant_between_frames():
    points = COORDS[:3].copy()
    estimate_image = points[1] + [1, 2]
    mapped = _similarity(COORDS, 0.4, 0.6, np.array([3, 10]))
    transform = fit_similarity(COORDS, mapped)
    estimate_crop = apply_transform(transform, estimate_image)
    result = ffhq_audit.localization_metrics(points, COORDS, transform, estimate_crop)
    assert result["l2_image_px"] == pytest.approx(np.sqrt(5))
    assert result["l2_crop_px"] == pytest.approx(0.4 * np.sqrt(5))
    assert result["d02_gt_crop_px"] == pytest.approx(4.0)
    assert result["d02_pred_image_px"] == pytest.approx(10.0)
    assert result["nme_pct_d02"] == pytest.approx(100 * np.sqrt(5) / 10)


@pytest.mark.parametrize(("which", "reason"), [(0, "degenerate_gt_d02"), (1, "degenerate_pred_d02")])
def test_ffhq_audit_rejects_degenerate_scale(which, reason):
    points = COORDS[:3].copy()
    coords = COORDS.copy()
    invalid = (points, coords)[which]
    invalid[2] = invalid[0]
    with pytest.raises(ValueError, match=reason):
        ffhq_audit.localization_metrics(points, coords, np.eye(2, 3), points[1])


def test_normalized_l2_error_rejects_zero_scale():
    coords = COORDS.copy()
    coords[2] = coords[0]
    with pytest.raises(ValueError, match="d_02"):
        normalized_l2_error(coords[1], coords[1] + 1, coords)

def test_contract_shapes():
    heatmaps = np.zeros((3, 64, 64, 7), dtype=np.float32)
    coords = np.zeros((3, 7, 2), dtype=np.float32)
    EyeDataLoader.validate_shapes(heatmaps, coords)


@pytest.mark.parametrize(
    ("heatmap_shape", "coord_shape"),
    [
        ((3, 64, 64, 6), (3, 7, 2)),   # wrong landmark count in heatmaps
        ((3, 32, 32, 7), (3, 7, 2)),   # wrong spatial resolution
        ((64, 64, 7), (3, 7, 2)),      # missing batch axis
        ((3, 64, 64, 7), (3, 7, 3)),   # wrong coordinate dimensionality
        ((3, 64, 64, 7), (2, 7, 2)),   # batch-size mismatch
    ],
)
def test_contract_shapes_reject_violations(heatmap_shape, coord_shape):
    with pytest.raises(ValueError):
        EyeDataLoader.validate_shapes(np.zeros(heatmap_shape), np.zeros(coord_shape))


def test_evaluate_sample_rejects_contract_violation():
    sample = EyeSample("open", "x", "L", Path("x"), Path("x"), np.zeros((64, 64, 6)), COORDS, np.ones(7))
    with pytest.raises(ValueError, match="heatmap contract"):
        baseline.evaluate_sample(sample)


# --- d_02 scale normalisation ----------------------------------------------

def test_intercanthal_distance_single_and_batch():
    assert EyeDataLoader.get_intercanthal_distance(COORDS) == pytest.approx(10.0)
    batch = np.stack([COORDS, COORDS * 2.0])
    np.testing.assert_allclose(EyeDataLoader.get_intercanthal_distance(batch), [10.0, 20.0])


def test_intercanthal_normalization_is_scale_and_translation_invariant():
    transformed = COORDS * 3.5 + np.array([11.0, -7.0])
    np.testing.assert_allclose(normalize_coordinates(COORDS), normalize_coordinates(transformed))


def test_batch_normalization_matches_single_sample():
    batch = np.stack([COORDS, COORDS * 0.25 + 5.0])
    expected = np.stack([normalize_coordinates(sample) for sample in batch])
    np.testing.assert_allclose(normalize_coordinates(batch), expected)


@pytest.mark.parametrize("scale", [0.1, 1.0, 2.5, 40.0])
@pytest.mark.parametrize("angle", [0.0, 0.7, np.pi])
def test_normalized_error_is_similarity_invariant(scale, angle):
    predicted, target = np.array([3.6, 4.8]), COORDS[1]
    shift = np.array([-13.0, 21.0])
    reference = normalized_l2_error(predicted, target, COORDS)
    transformed = normalized_l2_error(
        _similarity(predicted, scale, angle, shift),
        _similarity(target, scale, angle, shift),
        _similarity(COORDS, scale, angle, shift),
    )
    assert reference == pytest.approx(1.0 / 10.0)
    assert transformed == pytest.approx(reference)


def test_non_positive_intercanthal_distance_is_rejected():
    degenerate = COORDS.copy()
    degenerate[2] = degenerate[0]
    with pytest.raises(ValueError):
        normalize_coordinates(degenerate)


def test_evaluate_sample_normalizes_pixel_error_by_d02():
    heatmaps = np.zeros((64, 64, 7))
    heatmaps[:, :, 1] = _delta_heatmap([(20, 30)])
    coords = np.zeros((7, 2))
    coords[0], coords[1], coords[2] = (10.0, 30.0), (23.0, 34.0), (50.0, 30.0)
    row = baseline.evaluate_sample(EyeSample("open", "s", "L", Path("h"), Path("i"), heatmaps, coords, np.full(7, 0.5)))
    assert row["d02"] == pytest.approx(40.0)
    assert row["l2_pixel_error"] == pytest.approx(5.0, abs=1e-3)
    assert row["l2_normalized_error"] == pytest.approx(5.0 / 40.0, abs=1e-4)


# --- spatial softmax and moments -------------------------------------------

def test_spatial_softmax_is_a_distribution():
    rng = np.random.default_rng(0)
    heatmap = rng.random((64, 64))
    probabilities = spatial_softmax(heatmap)
    assert probabilities.shape == (64, 64)
    assert np.all(probabilities > 0)
    assert probabilities.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(spatial_softmax(heatmap + 3.0), probabilities)


def test_spatial_softmax_rejects_bad_input():
    with pytest.raises(ValueError):
        spatial_softmax(np.zeros((4, 4, 2)))
    with pytest.raises(ValueError):
        spatial_softmax(np.zeros((4, 4)), temperature=0.0)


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


def test_two_peak_moments_match_closed_form():
    # Two equal peaks at x=10 and x=30 on row y=20: mean (20, 20), var_x = 100, var_y = 0, ERE = 10.
    moments = heatmap_moments(_delta_heatmap([(10, 20), (30, 20)]))
    np.testing.assert_allclose(moments["mean"], [20.0, 20.0], atol=1e-6)
    np.testing.assert_allclose(moments["covariance"], [[100.0, 0.0], [0.0, 0.0]], atol=1e-4)
    assert moments["ere"] == pytest.approx(10.0, abs=1e-4)
    assert moments["anisotropy"] > 1e6
    assert moments["entropy"] == pytest.approx(np.log(2.0), abs=1e-6)


def test_diagonal_peaks_give_rotated_covariance():
    moments = heatmap_moments(_delta_heatmap([(10, 10), (30, 30)]))
    covariance = np.asarray(moments["covariance"])
    np.testing.assert_allclose(covariance, [[100.0, 100.0], [100.0, 100.0]], atol=1e-4)
    np.testing.assert_allclose(moments["eigenvalues"][0], 200.0, atol=1e-4)


def test_ere_grows_with_spread():
    sharp = heatmap_moments(_delta_heatmap([(32, 32)]))["ere"]
    broad = heatmap_moments(_delta_heatmap([(22, 32), (42, 32)]))["ere"]
    assert sharp < 1e-3 < broad


# --- confidence metrics -----------------------------------------------------

def test_ause_is_zero_for_oracle_ranking():
    errors = np.array([0.1, 0.5, 2.0, 4.0])
    assert baseline.ause(-errors, errors) == pytest.approx(0.0)
    assert baseline.ause(errors, errors) > 0.0


def test_spearman_recovers_synthetic_monotonic_relations():
    x = np.arange(10, dtype=float)
    assert baseline.spearman_correlation(x, x ** 3)[0] == pytest.approx(1.0)
    assert baseline.spearman_correlation(x, -np.exp(x))[0] == pytest.approx(-1.0)
    rho, p_value = baseline.spearman_correlation(x, -np.exp(x))
    assert p_value < 1e-6


def test_spearman_ties_use_average_ranks():
    x = np.array([1.0, 2.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    expected = np.corrcoef([1.0, 2.5, 2.5, 4.0], [1.0, 2.0, 3.0, 4.0])[0, 1]
    assert baseline.spearman_correlation(x, y)[0] == pytest.approx(expected)


def test_spearman_constant_input_is_nan_without_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rho, p_value = baseline.spearman_correlation(np.full(5, 0.7), np.arange(5.0))
    assert np.isnan(rho) and np.isnan(p_value)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.array([1.0, 2.0]), np.array([2.0, 1.0])),            # fewer than 3 pairs
        (np.arange(5.0), np.arange(4.0)),                        # unpaired
        (np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0])),  # non-finite
    ],
)
def test_spearman_rejects_insufficient_or_malformed_input(a, b):
    with pytest.raises(ValueError):
        baseline.spearman_correlation(a, b)


def test_ece_is_zero_when_confidence_matches_accuracy():
    confidence = np.array([1.0, 1.0, 0.0, 0.0])
    normalized_errors = np.array([0.01, 0.02, 0.2, 0.3])
    assert baseline.expected_calibration_error(confidence, normalized_errors) == pytest.approx(0.0)


# --- FFHQ loading and ground-truth scoring ----------------------------------

def test_ffhq_samples_pair_with_their_own_outputs(tmp_path):
    split = tmp_path / "ffhq"
    (split / "heatmaps" / "00000").mkdir(parents=True)
    (split / "output" / "00000").mkdir(parents=True)
    for index, sample_id in enumerate(["00011", "00013"]):
        np.save(split / "output" / "00000" / f"{sample_id}_final_coords.npy", np.full((2, 7, 2), float(index)))
        (split / "output" / "00000" / f"{sample_id}_confidence_scores.txt").write_text(
            f"left: {' '.join([str(index + 0.1)] * 7)}\nright: {' '.join([str(index + 0.2)] * 7)}\n"
        )
        for eye in ("left", "right"):
            np.save(split / "heatmaps" / "00000" / f"{sample_id}_{eye}.npy", np.zeros((64, 64, 7), dtype=np.float32))
    samples = list(EyeDataLoader(tmp_path).iter_samples(splits=("ffhq",)))
    assert len(samples) == 4
    for sample in samples:
        index = ["00011", "00013"].index(sample.sample_id)
        assert sample.confidence_scores[0] == pytest.approx(index + (0.1 if sample.eye == "left" else 0.2))


# --- crop transform ---------------------------------------------------------

def test_refined_peaks_recover_subpixel_centroid():
    heatmaps = np.zeros((64, 64, 2))
    heatmaps[30, 20, 0], heatmaps[30, 21, 0] = 1.0, 1.0   # centroid between columns 20 and 21
    heatmaps[10, 40, 1] = 1.0
    np.testing.assert_allclose(refined_peaks(heatmaps), [[20.5, 30.0], [40.0, 10.0]])


@pytest.mark.parametrize("angle", [0.0, 0.03, -0.5])
def test_fit_similarity_recovers_known_transform(angle):
    rng = np.random.default_rng(1)
    source = rng.uniform(200, 800, size=(7, 2))
    target = _similarity(source, 1 / 2.4, angle, np.array([-250.0, -190.0]))
    matrix = fit_similarity(source, target)
    np.testing.assert_allclose(apply_transform(matrix, source), target, atol=1e-6)
    assert transform_rmse(matrix, source, target) < 1e-6


def test_fit_similarity_rejects_mismatched_points():
    with pytest.raises(ValueError):
        fit_similarity(np.zeros((7, 2)), np.zeros((6, 2)))


def _ffhq_fixture(tmp_path, monkeypatch, annotated_iris):
    """One FFHQ eye whose 7 detector points map onto heatmap peaks by x/2.5 - (200, 180)."""
    peaks = np.array([[10, 30], [30, 28], [52, 31], [30, 20], [40, 28], [30, 36], [20, 28]], dtype=float)
    image_coords = (peaks + np.array([200.0, 180.0])) * 2.5
    heatmaps = np.zeros((64, 64, 7))
    for channel, (x, y) in enumerate(peaks.astype(int)):
        heatmaps[y, x, channel] = 10.0
    annotated = image_coords[:3].copy()
    annotated[1] = annotated_iris
    gt_dir = tmp_path / "gt"
    (gt_dir / "annotations_pts").mkdir(parents=True)
    np.savetxt(gt_dir / "annotations_pts" / "00042_l_pts.txt", annotated.T)
    monkeypatch.setattr(baseline, "GROUND_TRUTH_DIR", gt_dir)
    return EyeSample("ffhq", "00042", "left", Path("h"), Path("i"), heatmaps, image_coords, np.full(7, 0.5))


def test_ffhq_is_scored_against_annotations_in_heatmap_frame(tmp_path, monkeypatch):
    # Annotated iris 3 heatmap px right and 4 down of the predicted peak at (30, 28): error = 5 px.
    sample = _ffhq_fixture(tmp_path, monkeypatch, annotated_iris=(np.array([33.0, 32.0]) + [200.0, 180.0]) * 2.5)
    row = baseline.evaluate_sample(sample)
    assert row["target_source"] == "annotation"
    assert row["crop_fit_rmse"] < 1e-6
    np.testing.assert_allclose([row["target_x"], row["target_y"]], [33.0, 32.0], atol=1e-6)
    assert row["d02"] == pytest.approx(np.hypot(42.0, 1.0))
    assert row["l2_pixel_error"] == pytest.approx(5.0, abs=1e-3)


def test_ffhq_without_annotation_is_not_evaluable(tmp_path, monkeypatch):
    sample = _ffhq_fixture(tmp_path, monkeypatch, annotated_iris=(0.0, 0.0))
    sample = EyeSample("ffhq", "99999", "left", sample.heatmap_path, sample.image_path,
                       sample.heatmap, sample.final_coords, sample.confidence_scores)
    row = baseline.evaluate_sample(sample)
    assert row["target_source"] == "none"
    assert np.isnan(row["l2_pixel_error"])


def test_ffhq_audit_accounts_for_missing_exports_and_bad_crop_fit(tmp_path, monkeypatch):
    sample = _ffhq_fixture(tmp_path, monkeypatch, annotated_iris=(575, 520))
    ffhq = tmp_path / "ffhq"
    bucket = Path("00000")
    output = ffhq / "output" / bucket
    heatmaps = ffhq / "heatmaps" / bucket
    output.mkdir(parents=True)
    heatmaps.mkdir(parents=True)
    np.save(output / "00042_final_coords.npy", np.stack([
        sample.final_coords, sample.final_coords - [200, 0],
    ]))
    (output / "00042_confidence_scores.txt").write_text(
        "left: 0.5 0.5 0.5 0.5 0.5 0.5 0.5\n", encoding="utf-8"
    )
    distorted = (sample.heatmap > 0).astype(np.float32)
    distorted[:, :, 3] = 0
    distorted[50, 50, 3] = 1
    np.save(heatmaps / "00042_left.npy", distorted)

    left, right = ffhq_audit.candidates(ffhq)
    assert left == (bucket, "00042", "left")
    assert right == (bucket, "00042", "right")
    assert ffhq_audit.audit_eye(ffhq, tmp_path / "gt", *left)["reason"] == "crop_fit_rmse_exceeds_limit"
    assert ffhq_audit.audit_eye(ffhq, tmp_path / "gt", *right)["reason"] == "missing_heatmap"
    distorted[50, 50, 3] = 1.0025
    np.save(heatmaps / "00042_left.npy", distorted)
    row = ffhq_audit.audit_eye(ffhq, tmp_path / "gt", *left)
    assert row["reason"] == "heatmap_outside_unit_interval"
    assert row["heatmap_max"] == pytest.approx(1.0025)


# --- tables and run log -----------------------------------------------------

def _open_sample(index: int, peak_x: int, confidence: float) -> EyeSample:
    heatmaps = np.zeros((64, 64, 7))
    heatmaps[:, :, 1] = _delta_heatmap([(peak_x, 30)])
    coords = np.zeros((7, 2))
    coords[0], coords[1], coords[2] = (10.0, 30.0), (20.0, 30.0), (50.0, 30.0)
    return EyeSample("open", f"s{index}", "L", Path("h"), Path("i"), heatmaps, coords, np.full(7, confidence))


def test_tables_and_run_log_record_config_and_exclusions(tmp_path, monkeypatch):
    rows = [baseline.evaluate_sample(_open_sample(i, 20 + i, 0.9 - 0.1 * i)) for i in range(4)]
    ffhq = _ffhq_fixture(tmp_path, monkeypatch, annotated_iris=(0.0, 0.0))
    unannotated = EyeSample("ffhq", "99999", "left", ffhq.heatmap_path, ffhq.image_path,
                            ffhq.heatmap, ffhq.final_coords, ffhq.confidence_scores)
    rows.append(baseline.evaluate_sample(unannotated))

    tables = tmp_path / "tables"
    metrics = baseline.write_tables(rows, tables)
    log = baseline.write_run_log(rows, tables, tmp_path)
    first = {name: (tables / name).read_bytes() for name in sorted(p.name for p in tables.iterdir())}

    assert metrics["all"]["n_samples"] == 5 and metrics["all"]["n_evaluable"] == 4
    assert metrics["all"]["spearman_rho"] == pytest.approx(-1.0)  # confidence falls as error grows
    assert metrics["ffhq"] == {"n_samples": 1, "n_evaluable": 0}  # below MIN_CORRELATION_SAMPLES, no metrics
    entries = dict(line.split(",", 1) for line in log.read_text(encoding="utf-8").splitlines()[1:])
    assert entries["softmax_beta"] == "10.0" and entries["failure_normalized_threshold"] == "0.05"
    assert entries["samples.ffhq"] == "1" and entries["evaluable.ffhq"] == "0"
    assert entries["excluded.ffhq.no_annotation"] == "1"
    assert "excluded.open.no_annotation" not in entries

    baseline.write_tables(rows, tables)
    baseline.write_run_log(rows, tables, tmp_path)
    assert {name: (tables / name).read_bytes() for name in first} == first  # reruns are identical
