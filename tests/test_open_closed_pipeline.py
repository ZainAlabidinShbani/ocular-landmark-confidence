"""Unit tests for the open/closed geometry audit, scale invariance, and GroupKFold integrity."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.data_loader import EyeDataLoader, EyeSample
from src.open_closed_geometry import (
    compute_iris_radii,
    compute_normalized_error,
    extract_open_closed_row,
    load_open_closed_samples,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ml_spec = importlib.util.spec_from_file_location(
    "ml_benchmark", PROJECT_ROOT / "scripts" / "04_open_closed_ml_benchmark.py"
)
ml_benchmark = importlib.util.module_from_spec(_ml_spec)
_ml_spec.loader.exec_module(ml_benchmark)

BASE_COORDS = np.array(
    [
        [12.0, 32.0],  # 0: canthus
        [32.0, 31.0],  # 1: iris center
        [52.0, 32.0],  # 2: canthus
        [32.0, 22.0],  # 3: iris top
        [41.0, 31.0],  # 4: iris right
        [32.0, 40.0],  # 5: iris bottom
        [23.0, 31.0],  # 6: iris left
    ],
    dtype=float,
)


def _similarity(points: np.ndarray, scale: float, angle: float, shift: np.ndarray) -> np.ndarray:
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return scale * (points @ rot.T) + shift


def _write_split_eye(root: Path, split: str, stem: str, eye_state: int) -> None:
    (root / split / "heatmaps").mkdir(parents=True, exist_ok=True)
    (root / split / "output").mkdir(parents=True, exist_ok=True)
    (root / split / "crop").mkdir(parents=True, exist_ok=True)
    hm = np.zeros((64, 64, 7), dtype=np.float32)
    hm[31, 32, 1] = 1.0
    np.save(root / split / "heatmaps" / f"{stem}.npy", hm)
    np.save(root / split / "output" / f"{stem}_final_coords.npy", BASE_COORDS[None, :, :])
    (root / split / "output" / f"{stem}_confidence_scores.txt").write_text(
        ": " + " ".join(["0.6"] * 7) + "\n", encoding="utf-8"
    )
    (root / split / "output" / f"{stem}_eyes_states.txt").write_text(
        f": {eye_state}\n", encoding="utf-8"
    )


def test_zero_ffhq_samples_loaded(tmp_path):
    _write_split_eye(tmp_path, "open", "00001_L", 1)
    _write_split_eye(tmp_path, "closed", "00002_R", 0)

    # Populate ffhq/ and ground_truth/ to verify they are never touched.
    ffhq_hm_dir = tmp_path / "ffhq" / "heatmaps" / "00000"
    ffhq_out_dir = tmp_path / "ffhq" / "output" / "00000"
    ffhq_hm_dir.mkdir(parents=True)
    ffhq_out_dir.mkdir(parents=True)
    np.save(ffhq_hm_dir / "00011_left.npy", np.zeros((64, 64, 7), dtype=np.float32))
    np.save(ffhq_out_dir / "00011_final_coords.npy", np.full((2, 7, 2), 500.0))
    (ffhq_out_dir / "00011_confidence_scores.txt").write_text(
        "left: " + " ".join(["0.5"] * 7) + "\nright: " + " ".join(["0.5"] * 7) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "ground_truth" / "FFHQ_00_01" / "annotations_pts").mkdir(parents=True)

    samples = list(load_open_closed_samples(tmp_path))
    assert len(samples) == 2
    assert {s.split for s in samples} == {"open", "closed"}
    assert all(s.split != "ffhq" for s in samples)

    rows = [extract_open_closed_row(s) for s in samples]
    assert {r["split"] for r in rows} == {"open", "closed"}

    processed = PROJECT_ROOT / "data" / "processed" / "open_closed_features.parquet"
    if processed.exists():
        df = pd.read_parquet(processed)
        assert set(df["split"].unique()) == {"open", "closed"}
        assert "ffhq" not in set(df["split"].unique())


def test_extract_open_closed_row_rejects_ffhq():
    hm = np.zeros((64, 64, 7), dtype=np.float32)
    sample = EyeSample("ffhq", "00011", "left", Path("h"), Path("i"), hm, BASE_COORDS, np.ones(7))
    with pytest.raises(ValueError, match="Only open/closed"):
        extract_open_closed_row(sample)


@pytest.mark.parametrize("scale", [0.25, 1.0, 3.7, 25.0])
@pytest.mark.parametrize("angle", [0.0, 0.45, -1.1, np.pi / 2])
def test_normalized_error_scale_and_rotation_invariance(scale, angle):
    coords = BASE_COORDS.copy()
    coords[1] = np.array([34.5, 32.0])  # offset from iris box center (32, 31)
    shift = np.array([-18.0, 47.0])

    box_center = coords[3:7].mean(axis=0)
    d1 = float(np.linalg.norm(coords[1] - box_center))
    r_iris = compute_iris_radii(coords)["r_iris"]
    d02 = float(EyeDataLoader.get_intercanthal_distance(coords))
    ref_r = compute_normalized_error(d1, r_iris)
    ref_d02 = compute_normalized_error(d1, d02)

    t_coords = _similarity(coords, scale, angle, shift)
    t_box_center = t_coords[3:7].mean(axis=0)
    t_d1 = float(np.linalg.norm(t_coords[1] - t_box_center))
    t_r_iris = compute_iris_radii(t_coords)["r_iris"]
    t_d02 = float(EyeDataLoader.get_intercanthal_distance(t_coords))

    assert compute_normalized_error(t_d1, t_r_iris) == pytest.approx(ref_r, rel=1e-9)
    assert compute_normalized_error(t_d1, t_d02) == pytest.approx(ref_d02, rel=1e-9)
    assert t_r_iris / t_d02 == pytest.approx(r_iris / d02, rel=1e-9)


def test_hybrid_features_use_dimensionless_lengths():
    df = pd.DataFrame([{feature: 1.0 for feature in ml_benchmark.HISTORICAL_HYBRID_FEATURES}])
    df = df.assign(d_02=40.0, ere_1_px=4.0, err_ere_d02_pct=10.0, ere_mean_px=6.0, imc_1=8.0)
    transformed = df.copy()
    lengths = ["d_02", "ere_1_px", "ere_mean_px", "imc_1"]
    transformed[lengths] *= 3.7

    features = ml_benchmark.normalized_hybrid_features(df)
    pd.testing.assert_frame_equal(features, ml_benchmark.normalized_hybrid_features(transformed))
    assert set(lengths).isdisjoint(features.columns)
    assert features.loc[0, "err_ere_d02_pct"] == 10.0
    assert features.loc[0, "ere_mean_over_d02"] == pytest.approx(0.15)
    assert features.loc[0, "imc_1_over_d02"] == pytest.approx(0.2)
    assert "ere_mean_over_d02" not in df


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_hybrid_rejects_invalid_scale(scale):
    with pytest.raises(ValueError, match="d_02 must be finite and positive"):
        ml_benchmark.normalized_hybrid_features(pd.DataFrame({"d_02": [scale]}))


def test_group_kfold_has_zero_subject_overlap():
    rng = np.random.default_rng(42)
    rows = []
    # 10 subjects: subjects 0..4 open, 5..8 closed, subject 9 split across open/closed (winking)
    for subj in range(10):
        for idx, eye in enumerate(("L", "R")):
            gt = 1 if (subj < 5 or (subj == 9 and idx == 1)) else 0
            rows.append({
                "split": "open" if gt == 1 else "closed",
                "subject_id": f"subj_{subj:03d}",
                "eye": eye,
                "eye_state_gt": gt,
                "eye_state_pred": gt,
                "conf_1": 0.7 if gt == 1 else 0.15 + rng.uniform(-0.05, 0.05),
                "conf_mean": 0.65 if gt == 1 else 0.2 + rng.uniform(-0.05, 0.05),
                "r_iris_over_d02": 0.22 + rng.normal(0, 0.01),
                "r_vert_over_d02": 0.20 + rng.normal(0, 0.01),
                "r_horiz_over_d02": 0.21 + rng.normal(0, 0.01),
                "r_vert_over_r_horiz": 0.95 if gt == 1 else 0.75 + rng.normal(0, 0.03),
                "err_geom_r_iris_pct": 10.0 if gt == 1 else 30.0 + rng.normal(0, 2.0),
                "err_geom_d02_pct": 2.2 if gt == 1 else 6.5 + rng.normal(0, 0.5),
                "err_decode_r_iris_pct": 4.0 if gt == 1 else 80.0 + rng.normal(0, 5.0),
                "err_decode_d02_pct": 0.9 if gt == 1 else 16.0 + rng.normal(0, 1.0),
                "err_ere_r_iris_pct": 28.0 if gt == 1 else 210.0 + rng.normal(0, 10.0),
                "err_ere_d02_pct": 6.0 if gt == 1 else 40.0 + rng.normal(0, 2.0),
                "ere_1_px": 2.5 if gt == 1 else 18.0 + rng.normal(0, 1.0),
                "d_02": 40.0,
                "ere_mean_px": 2.8 if gt == 1 else 17.0 + rng.normal(0, 1.0),
                "entropy_1": 4.0 if gt == 1 else 7.5 + rng.normal(0, 0.2),
                "entropy_mean": 4.1 if gt == 1 else 7.4 + rng.normal(0, 0.2),
                "anisotropy_1": 1.3 + rng.uniform(0, 0.3),
                "pdr_1": 0.1 if gt == 1 else 0.7 + rng.uniform(-0.1, 0.1),
                "imc_1": 1.0 if gt == 1 else 15.0 + rng.normal(0, 2.0),
                "heatmap_energy_1": 24.0 if gt == 1 else 7.0 + rng.normal(0, 1.0),
                "heatmap_energy_mean": 22.0 if gt == 1 else 8.0 + rng.normal(0, 1.0),
            })
    df = pd.DataFrame(rows)

    gkf = GroupKFold(n_splits=5)
    groups = df["subject_id"].to_numpy()
    y = df["eye_state_gt"].to_numpy()
    for train_idx, test_idx in gkf.split(df, y, groups=groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))

    metrics_df, predictions = ml_benchmark.run_group_kfold_benchmark(df)
    assert len(metrics_df) == 7
    assert {"Hybrid_LightGBM", ml_benchmark.HISTORICAL_HYBRID} <= predictions.keys()
    assert (metrics_df["n_samples"] == len(df)).all()
