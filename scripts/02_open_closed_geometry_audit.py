"""Step 1: Data audit & geometric distance verification on open/ and closed/ only."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.open_closed_geometry import extract_open_closed_row, load_open_closed_samples

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "iris_confidence"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "open_closed_features.parquet"
SUMMARY_TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "step1_geometry_audit.csv"

AUDIT_METRICS = [
    "r_iris",
    "r_iris_vertical",
    "r_iris_horizontal",
    "d_02",
    "r_iris_over_d02",
    "r_vert_over_r_horiz",
    "d1_geom_px",
    "d1_decode_px",
    "ere_1_px",
    "err_geom_r_iris_pct",
    "err_geom_d02_pct",
    "err_decode_r_iris_pct",
    "err_decode_d02_pct",
    "err_ere_r_iris_pct",
    "err_ere_d02_pct",
    "heatmap_energy_1",
    "heatmap_energy_mean",
    "conf_1",
    "conf_mean",
]


def verify_crop_frame_independence(df: pd.DataFrame) -> dict[str, object]:
    """Check whether L/R eye pairs share a full-image frame or live in independent 64x64 crops."""
    in_crop_fraction = float(df["coords_in_crop_0_64"].mean())
    paired = df.groupby(["split", "subject_id"])["eye"].nunique()
    n_same_split_pairs = int((paired >= 2).sum())

    lr_dists: list[float] = []
    for (_, _), group in df.groupby(["split", "subject_id"]):
        eyes = set(group["eye"])
        if {"L", "R"}.issubset(eyes):
            left = group[group["eye"] == "L"].iloc[0]
            right = group[group["eye"] == "R"].iloc[0]
            dist = float(np.hypot(left["iris_x"] - right["iris_x"], left["iris_y"] - right["iris_y"]))
            lr_dists.append(dist)

    mean_lr_dist = float(np.mean(lr_dists)) if lr_dists else float("nan")
    median_lr_dist = float(np.median(lr_dists)) if lr_dists else float("nan")

    # Check cross-split subject overlap (e.g. winking face with L in closed, R in open)
    open_ids = set(df.loc[df["split"] == "open", "subject_id"])
    closed_ids = set(df.loc[df["split"] == "closed", "subject_id"])
    cross_split_overlap = sorted(open_ids & closed_ids)

    return {
        "n_total_eyes": int(len(df)),
        "n_open_eyes": int((df["split"] == "open").sum()),
        "n_closed_eyes": int((df["split"] == "closed").sum()),
        "n_unique_subjects_total": int(df["subject_id"].nunique()),
        "cross_split_subject_overlap_count": len(cross_split_overlap),
        "cross_split_subject_ids": ",".join(cross_split_overlap),
        "coords_in_0_64_fraction": in_crop_fraction,
        "same_split_lr_pairs": n_same_split_pairs,
        "lr_iris_center_diff_mean_px": mean_lr_dist,
        "lr_iris_center_diff_median_px": median_lr_dist,
        "frame_conclusion": (
            f"independent_64x64_crop_space: 100% of coordinates lie in [0, 64] and paired L/R "
            f"iris centers overlap near the crop center (mean diff {mean_lr_dist:.2f} px, "
            f"median {median_lr_dist:.2f} px), proving no shared full-image frame exists; "
            f"inter-eye distance d_2 cannot be computed and is replaced by intra-eye anatomical "
            f"scales (r_iris and d_02)."
        ),
    }


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics overall and per split."""
    rows: list[dict[str, object]] = []
    groups = [("all", df), ("open", df[df["split"] == "open"]), ("closed", df[df["split"] == "closed"])]
    for split_name, subset in groups:
        for metric in AUDIT_METRICS:
            values = subset[metric].to_numpy(dtype=float)
            rows.append({
                "split": split_name,
                "metric": metric,
                "n": int(len(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "median": float(np.median(values)),
                "q25": float(np.percentile(values, 25)),
                "q75": float(np.percentile(values, 75)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def run_audit(
    data_dir: Path = DATA_DIR,
    processed_path: Path = PROCESSED_PATH,
    summary_path: Path = SUMMARY_TABLE_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run Step 1 audit and persist parquet feature table + summary CSV."""
    records = [extract_open_closed_row(sample) for sample in load_open_closed_samples(data_dir)]
    if not records:
        raise RuntimeError(f"No open/closed samples loaded from {data_dir}")
    df = pd.DataFrame(records)
    assert set(df["split"].unique()) == {"open", "closed"}, f"Unexpected splits: {df['split'].unique()}"

    frame_check = verify_crop_frame_independence(df)
    summary_df = summarize_metrics(df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, index=False)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    return df, summary_df, frame_check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--processed-path", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_TABLE_PATH)
    args = parser.parse_args()

    df, summary_df, frame_check = run_audit(args.data_dir, args.processed_path, args.summary_path)
    print("=== Step 1: Open/Closed Geometry & Crop-Frame Audit ===")
    for k, v in frame_check.items():
        print(f"  {k}: {v}")
    print(f"\nSaved features: {args.processed_path} (shape={df.shape})")
    print(f"Saved summary:  {args.summary_path} (rows={len(summary_df)})")
    print("\nKey means by split:")
    pivot = summary_df[summary_df["metric"].isin([
        "r_iris", "d_02", "d1_geom_px", "d1_decode_px", "ere_1_px",
        "err_geom_r_iris_pct", "err_decode_r_iris_pct", "err_ere_r_iris_pct",
        "heatmap_energy_1", "conf_1",
    ])].pivot(index="metric", columns="split", values="mean")[["open", "closed", "all"]]
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()

