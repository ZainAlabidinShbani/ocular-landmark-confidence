"""Calibrate Landmark 1 on the exact frozen FFHQ face assignments."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import (
    exceedance_probability, expected_error, face_conformal_quantile, fit_temperature,
    fixed_center_ere, frozen_roles, quantile_bin_radius, reliability_bins, spatial_nll,
)
from src.heatmap_moments import expected_coordinates
from src.single_pass_descriptors import describe_channel

alignment_example = import_module("scripts.07_generate_deliverable_figures").alignment_example
METHODS = (
    "Baseline_FBX_Confidence", "Fixed_Temp_ERE (T=1.0)", "Fitted_Temp_ERE (T_1)",
    "Empirical_Calibrated_Energy", "Empirical_Calibrated_MinorEigen", "Empirical_Calibrated_AnisoGaussian",
)
SHORT = dict(zip(METHODS, ("FBX confidence", "Fixed ERE", "Fitted ERE", "Energy", "Minor eigenvalue", "Gaussian MSE/KL")))
EVENTS = ("p75_development", "p90_development", "nme_gt_5pct", "crop_ge_2px")
UNITS = {"nme_pct_d02": 0.1, "l2_crop_px": 0.05}
ALPHAS = (0.05, 0.10)
COLORS = dict(zip(METHODS, ("#555555", "#0072b2", "#56b4e9", "#d55e00", "#009e73", "#a34c90")))


def read_frozen_cohort(path: Path, manifest_path: Path) -> pd.DataFrame:
    fields = ["face_id", "eye", "bucket", "heatmap", "outer_test_fold",
              *(f"outer_{i}_role" for i in range(1, 6)), "nme_pct_d02",
              "l2_crop_px", "d02_pred_crop_px", "confidence_1"]
    dtype = {"face_id": str, "bucket": str}
    rows = pd.read_csv(path, dtype=dtype).sort_values(["face_id", "eye"]).reset_index(drop=True)
    manifest = pd.read_csv(manifest_path, dtype=dtype)
    frozen = manifest.loc[manifest.status.eq("evaluable"), fields].sort_values(["face_id", "eye"])
    pd.testing.assert_frame_equal(rows[fields], frozen.reset_index(drop=True), check_dtype=False)
    if len(rows) != 151 or rows.face_id.nunique() != 76:
        raise ValueError("Expected the frozen 151-eye, 76-face cohort")
    for fold in range(1, 6):
        frozen_roles(rows, fold)
    return rows


def extract(cohort: pd.DataFrame, data: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    heatmaps, targets, centers, descriptors = [], [], [], []
    for row in cohort.itertuples(index=False):
        _, _, mapped, _, plane = alignment_example(row, data)
        heatmaps.append(plane)
        targets.append(mapped[1])
        centers.append(expected_coordinates(plane))
        descriptors.append(describe_channel(plane))
    maps, targets, centers = map(np.asarray, (heatmaps, targets, centers))
    np.testing.assert_allclose(np.linalg.norm(centers-targets, axis=1), cohort.l2_crop_px, atol=1e-10)
    return maps, targets, centers, pd.DataFrame(descriptors)


def fold_scores(cohort: pd.DataFrame, maps: np.ndarray, centers: np.ndarray,
                desc: pd.DataFrame, dev: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    d02 = cohort.d02_pred_crop_px.to_numpy()
    # Combine Gaussian residuals with equal weight on their development ECDF scales.
    ranks = []
    for field in ("gaussian_mse", "gaussian_kl"):
        values = desc[field].to_numpy()
        reference = np.sort(values[dev])
        ranks.append(np.searchsorted(reference, values, side="right") / len(reference))
    return dict(zip(METHODS, (
        -cohort.confidence_1.to_numpy(),
        fixed_center_ere(maps, centers, 1.0) / d02,
        fixed_center_ere(maps, centers, temperature) / d02,
        -desc.energy.to_numpy(),
        desc.cov_lambda2.to_numpy() / d02**2,
        np.mean(ranks, axis=0),
    )))


def evaluate_folds(cohort: pd.DataFrame, data: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    maps, targets, centers, desc = extract(cohort, data)
    faces = cohort.face_id.to_numpy()
    nme, crop = (cohort[unit].to_numpy() for unit in UNITS)
    predictions, intervals, temperatures = [], [], []
    for fold in range(1, 6):
        roles = frozen_roles(cohort, fold)
        dev = roles["fit"] | roles["validation"]
        cal, test = roles["calibration"], roles["test"]
        temperature = fit_temperature(maps[dev], targets[dev])
        p75, p90 = np.quantile(nme[dev], [0.75, 0.90])
        temperatures.append({
            "fold": fold, "fitted_temperature": temperature,
            "development_faces": len(set(faces[dev])),
            "p75_development_nme": p75, "p90_development_nme": p90,
            **{f"{split}_nll_{name}": float(spatial_nll(maps[mask], targets[mask], t).mean())
               for split, mask in (("dev", dev), ("test", test))
               for name, t in (("fixed", 1.0), ("fitted", temperature))},
        })
        events = dict(zip(EVENTS, (nme > p75, nme > p90, nme > 5.0, crop >= 2.0)))
        fields = ["face_id", "eye", "nme_pct_d02", "l2_crop_px"]
        held_out = cohort.loc[test, fields].assign(fold=fold)
        scores = fold_scores(cohort, maps, centers, desc, dev, temperature)
        expected = {}
        for name, score in scores.items():
            nme_hat = expected_error(score[dev], nme[dev], score)
            crop_hat = expected_error(score[dev], crop[dev], score)
            expected[name] = dict(zip(UNITS, (nme_hat, crop_hat)))
            # Native ranking for the three references. Empirical NME ranking for the calibrated descriptors.
            ranking = score[test] if name in METHODS[:3] else nme_hat[test]
            row = held_out.assign(method=name, raw_score=score[test], ranking_score=ranking,
                                  expected_nme=nme_hat[test], expected_crop_px=crop_hat[test])
            for endpoint, event in events.items():
                row[f"event_{endpoint}"] = event[test]
                row[f"prob_{endpoint}"] = exceedance_probability(score[dev], event[dev], score[test])
            predictions.append(row)
        for unit, floor in UNITS.items():
            error = cohort[unit].to_numpy()
            for alpha in ALPHAS:
                specs = [("constant", "none", np.ones(len(cohort)))]
                for name in METHODS:
                    specs.append(("adaptive", name, np.maximum(expected[name][unit], floor)))
                for kind, name, scale in specs:
                    q, rank, n = face_conformal_quantile(error[cal] / scale[cal], faces[cal], alpha)
                    intervals.append(held_out.assign(
                        unit=unit, alpha=alpha, interval=kind, method=name,
                        radius=q * scale[test], n_cal_faces=n, quantile_rank=rank, quantile=q,
                    ))
                for name, score in scores.items():
                    radius = quantile_bin_radius(score[dev], error[dev], score[test], alpha)
                    intervals.append(held_out.assign(
                        unit=unit, alpha=alpha, interval="empirical_tertiles", method=name, radius=radius,
                    ))
    return pd.concat(predictions, ignore_index=True), pd.concat(intervals, ignore_index=True), pd.DataFrame(temperatures)


def risk_curve(score: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected retained-set risk at each coverage, averaging tied orderings."""
    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    sizes = np.diff(np.r_[starts, len(score)])
    averaged = np.repeat(np.add.reduceat(errors[order], starts) / sizes, sizes)
    n = np.arange(1, len(errors)+1)
    return n / len(errors), np.cumsum(averaged) / n


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y, scores)) if np.unique(y).size > 1 else np.nan


def score_metrics(group: pd.DataFrame, cohort_thresholds: dict[str, float]) -> dict[str, float]:
    y = group.nme_pct_d02.to_numpy()
    score = group.ranking_score.to_numpy()
    expected = group.expected_nme.to_numpy()
    _, risk = risk_curve(score, y)
    _, oracle = risk_curve(y, y)
    output = {"ause_nme_pp": (risk-oracle).mean(), "mae_expected_nme": np.abs(expected-y).mean()}
    for name, stat in (("spearman", spearmanr), ("pearson", pearsonr)):
        output[name] = stat(score, y).statistic if np.ptp(score) and np.ptp(y) else np.nan
    for name in EVENTS:
        event = group[f"event_{name}"].to_numpy()
        prob = group[f"prob_{name}"].to_numpy()
        bins = reliability_bins(event, prob)
        output[f"events_{name}"] = event.sum()
        output[f"ece_{name}"] = np.average(abs(bins.observed-bins.predicted), weights=bins.n)
        output[f"brier_{name}"] = np.mean((event-prob)**2)
        output[f"auroc_{name}"] = auroc(event, score)
    for name, cutoff in cohort_thresholds.items():
        event = y > cutoff
        output[f"threshold_{name}_nme"] = cutoff
        output[f"events_{name}"] = event.sum()
        output[f"auroc_{name}"] = auroc(event, score)
    return output


def interval_metrics(group: pd.DataFrame) -> dict[str, float]:
    within = group.radius.ge(group[group.unit.iloc[0]])
    by_face = within.groupby(group.face_id)
    return {
        "eye_coverage": within.mean(), "face_mean_eye_coverage": by_face.mean().mean(),
        "face_all_eyes_coverage": by_face.all().mean(),
        "mean_radius": group.radius.mean(), "mean_width": 2 * group.radius.mean(),
        "unbounded_eye_count": np.isinf(group.radius).sum(),
    }


def bootstrap_intervals(group: pd.DataFrame) -> dict[str, float]:
    within = group.radius.ge(group[group.unit.iloc[0]])
    frame = pd.DataFrame({"face": group.face_id, "covered": within, "radius": group.radius})
    face = frame.groupby("face").covered.agg(["sum", "count", "mean", "all"])
    radius = frame.groupby("face").radius.mean().to_numpy()
    rng = np.random.default_rng(42)
    idx = rng.integers(len(face), size=(1000, len(face)))
    draws = {
        "eye_coverage": face["sum"].to_numpy()[idx].sum(axis=1)/face["count"].to_numpy()[idx].sum(axis=1),
        "face_mean_eye_coverage": face["mean"].to_numpy()[idx].mean(axis=1),
        "face_all_eyes_coverage": face["all"].to_numpy()[idx].mean(axis=1),
    }
    # Reweight face mean radii by eye count to match the reported eye-weighted width.
    n_eyes = face["count"].to_numpy()[idx]
    draws["mean_width"] = 2 * (radius[idx]*n_eyes).sum(axis=1)/n_eyes.sum(axis=1)
    return {f"{metric}_{tail}": np.quantile(values, q, method="nearest")
            for metric, values in draws.items() for tail, q in (("lo", 0.025), ("hi", 0.975))}


def bootstrap_scores(group: pd.DataFrame, cutoffs: dict[str, float]) -> dict[str, float]:
    rng = np.random.default_rng(42)
    faces = list(group.groupby("face_id").indices.values())
    rows = []
    for draw in rng.integers(len(faces), size=(300, len(faces))):
        selected = np.concatenate([faces[i] for i in draw])
        rows.append(score_metrics(group.iloc[selected], cutoffs))
    sampled = pd.DataFrame(rows)
    metrics = [col for col in sampled if not col.startswith(("events_", "threshold_"))]
    return {f"{metric}_{tail}": sampled[metric].quantile(q)
            for metric in metrics for tail, q in (("lo", 0.025), ("hi", 0.975))}


def summarize(predictions: pd.DataFrame, intervals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # The full-cohort cutoffs are descriptive operating points, computed only after all predictions.
    p75, p90 = np.quantile(predictions.loc[predictions.method.eq(METHODS[0]), "nme_pct_d02"], [0.75, 0.90])
    cutoffs = {"p75_cohort": p75, "p90_cohort": p90}
    report, bounds = [], []
    for fold in (0, 1, 2, 3, 4, 5):
        relevant = predictions if fold == 0 else predictions[predictions.fold.eq(fold)]
        for name, group in relevant.groupby("method", sort=False):
            report.append({"fold": fold, "method": name, "eyes": len(group), "faces": group.face_id.nunique(),
                           **score_metrics(group, cutoffs),
                           **(bootstrap_scores(group, cutoffs) if fold == 0 else {})})
        relevant = intervals if fold == 0 else intervals[intervals.fold.eq(fold)]
        fields = ["unit", "alpha", "interval", "method"]
        for keys, group in relevant.groupby(fields, sort=False):
            quantile_fields = {key: group[key].iloc[0] for key in ("n_cal_faces", "quantile_rank", "quantile")} if fold else {}
            bounds.append({**dict(zip(fields, keys)), "fold": fold, "eyes": len(group),
                           "faces": group.face_id.nunique(), **quantile_fields, **interval_metrics(group),
                           **(bootstrap_intervals(group) if fold == 0 else {})})
    return pd.DataFrame(report), pd.DataFrame(bounds)


def plot(predictions: pd.DataFrame, bounds: pd.DataFrame, path: Path) -> None:
    fig, grid = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for i, endpoint in enumerate(EVENTS[:2]):
        ax = grid[0, i]
        for name, rows in predictions.groupby("method", sort=False):
            bins = reliability_bins(rows[f"event_{endpoint}"], rows[f"prob_{endpoint}"])
            ax.plot(bins.predicted, bins.observed, marker="o", ms=4, color=COLORS[name], label=SHORT[name])
        ax.plot([0, 1], [0, 1], color="0.5", linestyle="--")
        ax.set(title=f"Reliability · development {endpoint[:3].upper()} NME", xlabel="Predicted exceedance",
               ylabel="Observed exceedance", xlim=(0, 1), ylim=(0, 1))
    grid[0, 0].legend(fontsize=8, loc="upper left")
    ax = grid[0, 2]
    for name, rows in predictions.groupby("method", sort=False):
        x, risk = risk_curve(rows.ranking_score.to_numpy(), rows.nme_pct_d02.to_numpy())
        ax.plot(x, risk, color=COLORS[name])
    x, oracle = risk_curve(rows.nme_pct_d02.to_numpy(), rows.nme_pct_d02.to_numpy())
    ax.plot(x, oracle, color="0.5", linestyle="--", label="Oracle")
    ax.legend(fontsize=8, loc="lower right")
    ax.set(title="Selective risk–coverage", xlabel="Retained fraction", ylabel="Mean NME (%)")
    for i, (unit, label) in enumerate(zip(UNITS, ("% of human canthus span", "crop px"))):
        ax = grid[1, i]
        finite = bounds[(bounds.fold == 0) & (bounds.unit == unit) & (bounds.alpha == 0.1)]
        for kind, marker in (("constant", "D"), ("adaptive", "o"), ("empirical_tertiles", "x")):
            sub = finite[finite.interval.eq(kind)]
            ax.scatter(sub.mean_width, sub.face_all_eyes_coverage, marker=marker,
                       c=[COLORS.get(name, "black") for name in sub.method], label=kind.replace("_", " "))
        ax.axhline(.9, color="0.5", linestyle="--")
        ax.set(title=f"90% bounds · {label}", xlabel=f"Mean width ({label})",
               ylabel="Faces with all eyes covered", ylim=(0.45, 1.015))
        if i == 0:
            ax.legend(fontsize=8, loc="lower right")
    ax = grid[1, 2]
    ax.axis("off")
    ax.text(0.06, 0.82, "Finite-sample face quantile", fontsize=13, weight="bold", transform=ax.transAxes)
    ax.text(0.06, 0.61, "12 calibration faces per outer fold\n90% rank = 12 of 12 · finite\n95% rank = 13 of 12 · unbounded",
            fontsize=11, linespacing=1.55, transform=ax.transAxes)
    ax.text(0.06, 0.34, "95% conformal widths are infinite.\nAll 151 eyes have crop error < 2 px.",
            fontsize=10, transform=ax.transAxes)
    fig.suptitle("Landmark 1 calibration and face-grouped error bounds · 151 FFHQ eyes / 76 faces", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/processed/ffhq_landmark1_cohort.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/tables/ffhq_gt_cohort_manifest.csv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/iris_confidence")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    cohort = read_frozen_cohort(args.cohort, args.manifest)
    predictions, intervals, temperatures = evaluate_folds(cohort, args.data_dir)
    benchmark, bounds = summarize(predictions, intervals)
    tables = args.output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in (
        ("task4_calibration_benchmark.csv", benchmark), ("task4_conformal_intervals.csv", bounds),
        ("task4_temperature_folds.csv", temperatures),
    ):
        frame.to_csv(tables / filename, index=False)
    predictions.to_csv(args.processed_dir / "task4_oof_predictions.csv", index=False)
    intervals.to_csv(args.processed_dir / "task4_oof_intervals.csv", index=False)
    plot(predictions, bounds, args.output_dir / "figures/task4_calibration_conformal.png")


if __name__ == "__main__":
    main()
