"""Reconcile FFHQ detector exports and freeze Landmark 1 evaluation splits."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
from pickle import UnpicklingError
import sys
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.crop_transform import apply_transform, fit_similarity, refined_peaks, transform_rmse
from src.data_loader import EyeDataLoader, _read_confidence
from src.heatmap_moments import expected_coordinates

baseline = import_module("scripts.01_baseline_landmark1")
SIDES = ("left", "right")
EPS = 1e-12
N_FOLDS = 5


def candidates(ffhq: Path) -> list[tuple[Path, str, str]]:
    """Include eyes with incomplete exports, before any loader filtering."""
    keys = set()
    for folder, pattern in (("heatmaps", "*.npy"), ("crop", "*.png")):
        for path in (ffhq / folder).rglob(pattern):
            face, _, side = path.stem.rpartition("_")
            if not face or side not in SIDES:
                raise ValueError(f"Unexpected FFHQ eye filename: {path}")
            keys.add((path.parent.relative_to(ffhq / folder), face, side))
    for suffix in ("_final_coords.npy", "_confidence_scores.txt", "_eyes_states.txt"):
        for path in (ffhq / "output").rglob(f"*{suffix}"):
            bucket = path.parent.relative_to(ffhq / "output")
            keys.update((bucket, path.name.removesuffix(suffix), side) for side in SIDES)
    if len({(face, side) for _, face, side in keys}) != len(keys):
        raise ValueError("An FFHQ eye appears in multiple buckets")
    return sorted(keys, key=lambda key: (key[1], key[2]))


class ExcludedEye(ValueError):
    """A candidate failed a data or geometry eligibility check."""


def checked_array(path: Path, read: Callable[[Path], np.ndarray],
                  shape: tuple[int, ...], field: str) -> np.ndarray:
    if not path.is_file():
        raise ExcludedEye(f"missing_{field}")
    try:
        values = np.asarray(read(path))
        valid = values.shape == shape and np.isfinite(values).all()
    except (OSError, EOFError, ValueError, TypeError, UnpicklingError):
        valid = False
    if not valid:
        raise ExcludedEye(f"invalid_{field}")
    return values


def side_checks(points: np.ndarray, detector: np.ndarray, side: str,
                box: np.ndarray | None, opposite_box: np.ndarray | None,
                opposite_points: np.ndarray | None) -> dict[str, bool | None]:
    """Check correspondence in full-image coordinates using both detector eyes."""
    index = SIDES.index(side)
    own, other = detector[index], detector[1 - index]
    iris = points[1]
    anchors = points[[0, 2]]
    return {
        "detector_side_matches": bool(np.linalg.norm(iris - own[1]) < np.linalg.norm(iris - other[1])),
        "canthus_order_matches": bool(
            np.linalg.norm(anchors - own[[0, 2]]) < np.linalg.norm(anchors - own[[2, 0]])
        ),
        "iris_in_own_box": None if box is None else bool(((box[0] <= iris) & (iris <= box[1])).all()),
        "box_side_matches": None if box is None or opposite_box is None else bool(
            np.linalg.norm(iris - box.mean(0)) < np.linalg.norm(iris - opposite_box.mean(0))
        ),
        "gt_avatar_left_screen_right": None if opposite_points is None else bool(
            (iris[0] - opposite_points[1, 0]) * (1 if side == "left" else -1) > 0
        ),
        "detector_avatar_left_screen_right": bool(detector[0, 1, 0] > detector[1, 1, 0]),
    }


def localization_metrics(points: np.ndarray, coords: np.ndarray, transform: np.ndarray,
                         estimate_crop: np.ndarray) -> dict[str, float]:
    """Measure errors and corresponding scales in full-image and crop frames."""
    scale = float(np.hypot(*transform[:, 0]))
    if not np.isfinite(scale) or scale <= EPS:
        raise ExcludedEye("degenerate_crop_scale")
    d_gt = float(np.linalg.norm(points[0] - points[2]))
    d_pred = float(EyeDataLoader.get_intercanthal_distance(coords))
    if min(d_gt, d_gt * scale) <= EPS:
        raise ExcludedEye("degenerate_gt_d02")
    if min(d_pred, d_pred * scale) <= EPS:
        raise ExcludedEye("degenerate_pred_d02")
    target_crop = apply_transform(transform, points)[1]
    estimate_image = np.linalg.solve(transform[:, :2], estimate_crop - transform[:, 2])
    crop_error = float(np.linalg.norm(estimate_crop - target_crop))
    image_error = float(np.linalg.norm(estimate_image - points[1]))
    return {
        "crop_px_per_image_px": scale,
        "d02_gt_image_px": d_gt,
        "d02_gt_crop_px": d_gt * scale,
        "d02_pred_image_px": d_pred,
        "d02_pred_crop_px": d_pred * scale,
        "l2_crop_px": crop_error,
        "l2_image_px": image_error,
        "nme_pct_d02": 100 * crop_error / (d_gt * scale),
    }


def optional_annotation(path: Path, shape: tuple[int, ...], field: str) -> np.ndarray | None:
    try:
        return checked_array(path, np.loadtxt, shape, field)
    except ExcludedEye:
        return None


def audit_eye(ffhq: Path, gt: Path, bucket: Path, face: str, side: str) -> dict:
    stem = f"{face}_{side}"
    output = ffhq / "output" / bucket
    heatmap_path = ffhq / "heatmaps" / bucket / f"{stem}.npy"
    point_path = gt / "annotations_pts" / f"{face}_{side[0]}_pts.txt"
    box_path = gt / "annotations_box" / f"{stem}.txt"
    other_side = SIDES[1 - SIDES.index(side)]
    landmarks_path = gt / "landmarks" / f"{face}_landmarks.txt"
    row = {
        "face_id": face, "eye": side, "bucket": bucket.as_posix(),
        "heatmap": heatmap_path.relative_to(ffhq).as_posix(),
        "has_crop": (ffhq / "crop" / bucket / f"{stem}.png").is_file(),
        "has_annotation_pts": point_path.is_file(),
        "has_annotation_box": box_path.is_file(),
        "has_face_landmarks": landmarks_path.is_file(),
        "target_source": "annotation" if point_path.is_file() else "none",
        "domain": "ffhq",
    }
    try:
        heatmap = checked_array(heatmap_path, np.load, EyeDataLoader.HEATMAP_SHAPE, "heatmap")
        if heatmap.dtype != np.float32:
            raise ExcludedEye("invalid_heatmap_dtype")
        lo, hi = float(heatmap.min()), float(heatmap.max())
        if lo < 0 or hi > 1:
            row.update(heatmap_min=lo, heatmap_max=hi)
            raise ExcludedEye("heatmap_outside_unit_interval")
        detector = checked_array(
            output / f"{face}_final_coords.npy",
            lambda path: np.asarray(np.load(path, allow_pickle=True), dtype=float),
            (2, *EyeDataLoader.COORDINATE_SHAPE), "final_coords",
        )
        confidence = checked_array(
            output / f"{face}_confidence_scores.txt", lambda path: _read_confidence(path, side),
            (7,), "confidence_scores",
        )
        if (confidence < 0).any() or (confidence > 1).any():
            raise ExcludedEye("confidence_outside_unit_interval")
        points = checked_array(point_path, np.loadtxt, (2, 3), "annotation_pts").T
        box = optional_annotation(box_path, (2, 2), "annotation_box")
        other_box = optional_annotation(gt / "annotations_box" / f"{face}_{other_side}.txt", (2, 2), "annotation_box")
        other_points = optional_annotation(gt / "annotations_pts" / f"{face}_{other_side[0]}_pts.txt",
                                           (2, 3), "annotation_pts")
        row["face_landmarks_valid"] = optional_annotation(landmarks_path, (98, 2), "face_landmarks") is not None
        row.update(side_checks(points, detector, side, box, other_box,
                               None if other_points is None else other_points.T))
        coords = detector[SIDES.index(side)]
        if np.linalg.norm(points[0] - points[2]) <= EPS:
            raise ExcludedEye("degenerate_gt_d02")
        if EyeDataLoader.get_intercanthal_distance(coords) <= EPS:
            raise ExcludedEye("degenerate_pred_d02")
        if not row["detector_side_matches"] or not row["canthus_order_matches"] or row["box_side_matches"] is False:
            raise ExcludedEye("side_correspondence_mismatch")
        peaks = refined_peaks(heatmap)
        transform = fit_similarity(coords, peaks)
        rmse = transform_rmse(transform, coords, peaks)
        row["crop_fit_rmse_px"] = rmse
        if rmse > baseline.MAX_CROP_FIT_RMSE:
            raise ExcludedEye("crop_fit_rmse_exceeds_limit")
        estimate = expected_coordinates(heatmap[:, :, baseline.TARGET_LANDMARK], baseline.BETA, baseline.TEMPERATURE)
        row.update(localization_metrics(points, coords, transform, estimate))
        row["confidence_1"] = float(confidence[baseline.TARGET_LANDMARK])
        row["historical_failure"] = (
            row["l2_crop_px"] > baseline.FAILURE_PIXEL_THRESHOLD
            or row["nme_pct_d02"] > 100 * baseline.FAILURE_NORMALIZED_THRESHOLD
        )
        row["success_norm_le_5pct"] = row["nme_pct_d02"] <= 100 * baseline.FAILURE_NORMALIZED_THRESHOLD
        row["success_crop_lt_2px"] = row["l2_crop_px"] < 2.0
    except ExcludedEye as exc:
        reason = str(exc)
        row.update(status="excluded", reason=reason)
    else:
        row.update(status="evaluable", reason="included")
    return row


def freeze_folds(cohort: pd.DataFrame) -> pd.DataFrame:
    """Assign one outer test fold and fit/validation/calibration roles per outer fold."""
    result = cohort.sort_values(["face_id", "eye"]).reset_index(drop=True).copy()
    groups = result["face_id"]
    splitter = GroupKFold(N_FOLDS)
    for fold, (development, test) in enumerate(splitter.split(result, groups=groups), start=1):
        roles = np.full(len(result), "fit", dtype=object)
        roles[test] = "test"
        result.loc[test, "outer_test_fold"] = fold
        inner = splitter.split(result.iloc[development], groups=groups.iloc[development])
        _, validation = next(inner)
        _, calibration = next(inner)
        roles[development[validation]] = "validation"
        roles[development[calibration]] = "calibration"
        result[f"outer_{fold}_role"] = roles
    result["outer_test_fold"] = result["outer_test_fold"].astype(int)
    return result


def summarize(manifest: pd.DataFrame, cohort: pd.DataFrame, gt: Path) -> pd.DataFrame:
    records = []
    for reason, subset in manifest.groupby("reason"):
        records.extend([("cohort", reason, "eyes", len(subset)), ("cohort", reason, "faces", subset.face_id.nunique())])
    records.extend([("cohort", "candidates", "eyes", len(manifest)),
                    ("cohort", "candidates", "faces", manifest.face_id.nunique())])
    for matched, subset in manifest.groupby("has_annotation_pts"):
        label = "matched_points" if matched else "unmatched_points"
        records.extend([("annotations", label, "eyes", len(subset)),
                        ("annotations", label, "faces", subset.face_id.nunique())])
    for folder in ("annotations_pts", "annotations_box", "landmarks"):
        records.append(("inventory", folder, "files", sum(1 for _ in (gt / folder).glob("*.txt"))))
    for col in ("historical_failure", "success_norm_le_5pct", "success_crop_lt_2px",
                "detector_side_matches", "canthus_order_matches", "iris_in_own_box", "box_side_matches",
                "gt_avatar_left_screen_right", "detector_avatar_left_screen_right", "face_landmarks_valid"):
        for value, count in cohort[col].value_counts(dropna=False).items():
            records.append(("check", col, str(value), count))
    for col in ("nme_pct_d02", "l2_crop_px", "l2_image_px", "crop_fit_rmse_px",
                "d02_gt_image_px", "d02_gt_crop_px", "d02_pred_image_px", "d02_pred_crop_px"):
        for stat, value in cohort[col].describe(percentiles=[.25, .5, .75, .9, .95]).items():
            records.append(("distribution", col, stat, value))
    for fold in range(1, N_FOLDS + 1):
        for role, subset in cohort.groupby(f"outer_{fold}_role"):
            records.extend([(f"outer_{fold}", role, "eyes", len(subset)),
                            (f"outer_{fold}", role, "faces", subset.face_id.nunique())])
    return pd.DataFrame(records, columns=["section", "item", "statistic", "value"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=baseline.DATA_DIR)
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "outputs/tables")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    ffhq = args.data_dir / "ffhq"
    gt = args.data_dir / "ground_truth/FFHQ_00_01"
    for path in (ffhq, gt / "annotations_pts", gt / "annotations_box", gt / "landmarks"):
        if not path.is_dir():
            raise FileNotFoundError(path)
    manifest = pd.DataFrame(audit_eye(ffhq, gt, *key) for key in candidates(ffhq))
    cohort = freeze_folds(manifest.loc[manifest["status"] == "evaluable"])
    split_columns = ["face_id", "eye", "outer_test_fold", *(f"outer_{i}_role" for i in range(1, N_FOLDS + 1))]
    manifest = manifest.merge(cohort[split_columns], on=["face_id", "eye"], how="left", validate="one_to_one")
    manifest["outer_test_fold"] = manifest["outer_test_fold"].astype("Int64")
    summary = summarize(manifest, cohort, gt)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.tables_dir / "ffhq_gt_cohort_manifest.csv", index=False)
    summary.to_csv(args.tables_dir / "ffhq_gt_cohort_summary.csv", index=False)
    cohort.to_csv(args.processed_dir / "ffhq_landmark1_cohort.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
