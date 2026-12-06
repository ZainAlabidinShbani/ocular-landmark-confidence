"""Benchmark single-pass heatmap descriptors on the frozen FFHQ cohort."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import EyeDataLoader
from src.single_pass_descriptors import REGIMES, describe_channel

BASE = {
    "confidence_1": -1, "energy": -1, "peak_height": -1, "ere_over_d02": 1,
    "entropy": 1, "cov_lambda1_over_d02_sq": 1, "cov_lambda2_over_d02_sq": 1,
    "cov_anisotropy": 1, "pdr": 1, "imc_over_d02": 1,
}
LOCAL = {
    "radial_mass_1.5": -1, "radial_mass_3": -1, "radial_mass_5": -1,
    "gaussian_lambda1_over_d02_sq": 1, "gaussian_lambda2_over_d02_sq": 1,
    "gaussian_anisotropy": 1, "gaussian_mse": 1, "gaussian_kl": 1,
}
MULTIMODAL = {"competing_pdr": 1, "competing_distance_over_d02": 1}
FOLDS = range(1, 6)
METRICS = ("spearman_rho", "pearson_r", "ause")


def controlled_maps() -> dict[str, np.ndarray]:
    y, x = np.indices((64, 64))

    def peak(cx: float, angle: float = 0.0, major: float = 1.3, minor: float = 1.0) -> np.ndarray:
        dx, dy = x - cx, y - 31.7
        u = np.cos(angle) * dx + np.sin(angle) * dy
        v = -np.sin(angle) * dx + np.cos(angle) * dy
        return np.exp(-0.5 * ((u / major) ** 2 + (v / minor) ** 2))

    return {
        "dominant_single": peak(31.3, angle=0.55, major=2.3),
        "nearby_competing": np.maximum(peak(28.3), 0.9 * peak(34.3)),
        "distant_competing": np.maximum(peak(20.3), 0.9 * peak(42.3)),
        "diffuse_map": np.full((64, 64), 0.2),
    }


def extract(cohort: pd.DataFrame, ffhq_dir: Path) -> pd.DataFrame:
    records = []
    for row in cohort.itertuples(index=False):
        heatmaps = np.load(ffhq_dir / row.heatmap)
        if heatmaps.dtype != np.float32 or heatmaps.shape != EyeDataLoader.HEATMAP_SHAPE:
            raise ValueError(f"{row.heatmap} violates the frozen FFHQ tensor contract")
        for channel in range(7):
            desc = describe_channel(heatmaps[:, :, channel])
            records.append({"face_id": row.face_id, "eye": row.eye, "channel": channel, **desc})
    return pd.DataFrame(records)


def prevalence(descriptors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [*descriptors.groupby("channel"), ("all", descriptors)]
    for channel, group in groups:
        for regime in REGIMES:
            subset = group[group.regime == regime]
            rows.append((channel, regime, len(subset), len(group), 100 * len(subset) / len(group),
                         subset.face_id.nunique()))
    return pd.DataFrame(rows, columns=["channel", "regime", "count", "n_maps", "percent", "n_faces"])


def association(score: np.ndarray, error: np.ndarray) -> dict[str, float]:
    """Higher score means more uncertainty. Integrate tie-averaged sparsification."""
    order = np.argsort(score, kind="stable")
    ordered_error = error[order]
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    sizes = np.diff(np.r_[starts, len(score)])
    tied_errors = np.repeat(np.add.reduceat(ordered_error, starts) / sizes, sizes)
    ause = float(np.mean(np.cumsum(tied_errors - np.sort(error)) / np.arange(1, len(error) + 1)))
    rho = r = np.nan
    if np.ptp(score) > 0 and np.ptp(error) > 0:
        rho = float(spearmanr(score, error).statistic)
        r = float(pearsonr(score, error).statistic)
    return dict(spearman_rho=rho, pearson_r=r, ause=ause)


def benchmark_landmark1(cohort: pd.DataFrame, descriptors: pd.DataFrame) -> pd.DataFrame:
    rows = cohort.merge(descriptors.query("channel == 1"), on=["face_id", "eye"], validate="one_to_one")
    scale = rows.d02_pred_crop_px
    if len(rows) != len(cohort) or not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Missing descriptors or invalid detector inter-canthal scale")
    for feature in ("ere", "imc", "competing_distance"):
        rows[f"{feature}_over_d02"] = rows[f"{feature}_px"] / scale
    for feature in ("cov_lambda1", "cov_lambda2", "gaussian_lambda1", "gaussian_lambda2"):
        rows[f"{feature}_over_d02_sq"] = rows[feature] / scale**2
    rows["gaussian_axis_cos2"] = np.cos(2 * rows.gaussian_theta_rad)
    rows["gaussian_axis_sin2"] = np.sin(2 * rows.gaussian_theta_rad)
    for regime in REGIMES:
        rows[f"is_{regime}"] = rows.regime.eq(regime).astype(int)
    rows["gaussian_fallback"] = rows.gaussian_status.ne("fitted").astype(int)

    scores = {
        **BASE, **LOCAL, **MULTIMODAL, "gaussian_axis_cos2": 1, "gaussian_axis_sin2": 1,
        **{f"is_{regime}": 1 for regime in REGIMES}, "gaussian_fallback": 1,
    }
    expanded = [*BASE, *LOCAL, "gaussian_axis_cos2", "gaussian_axis_sin2", "gaussian_fallback"]
    ablations = {
        "ridge_baseline": list(BASE),
        "ridge_plus_local": expanded,
        "ridge_plus_multimodal": [*expanded, *MULTIMODAL, *(f"is_{r}" for r in REGIMES)],
    }
    records = []
    y = rows.nme_pct_d02.to_numpy()
    if set(rows.outer_test_fold) != set(FOLDS) or not np.isfinite(y).all():
        raise ValueError("Expected five frozen test folds and finite annotation-based NME")
    predictions = {name: np.empty(len(rows)) for name in ablations}
    for fold in FOLDS:
        role = rows[f"outer_{fold}_role"]
        test = role.eq("test")
        fit = role.eq("fit")
        if (not role.groupby(rows.face_id).nunique().eq(1).all()
                or not test.equals(rows.outer_test_fold.eq(fold))
                or not test.any() or not fit.any()):
            raise ValueError(f"Invalid frozen subject partition in fold {fold}")
        signals = {name: direction * rows.loc[test, name].to_numpy() for name, direction in scores.items()}
        for name, features in ablations.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(rows.loc[fit, features], y[fit])
            signals[name] = predictions[name][test] = model.predict(rows.loc[test, features])
        for name, signal in signals.items():
            records.append({
                "descriptor": name, "scope": "test_fold", "fold": fold, "n_eyes": int(test.sum()),
                "n_faces": rows.loc[test, "face_id"].nunique(), **association(signal, y[test]),
            })
    per_fold = pd.DataFrame(records)
    summary = per_fold.groupby("descriptor", sort=False)[list(METRICS)].mean().reset_index()
    summary = summary.assign(scope="fold_mean", n_eyes=len(rows), n_faces=rows.face_id.nunique())
    for metric in METRICS:
        summary[f"{metric}_defined_folds"] = summary.descriptor.map(per_fold.groupby("descriptor")[metric].count())

    # Resample entire faces for intervals on the pooled, fixed OOF predictions.
    by_face = list(rows.groupby("face_id").indices.values())
    rng = np.random.default_rng(42)
    resamples = [np.concatenate([by_face[i] for i in draw])
                 for draw in rng.integers(len(by_face), size=(500, len(by_face)))]
    pooled = []
    direct_scores = {name: direction * rows[name].to_numpy() for name, direction in scores.items()}
    for name, prediction in {**direct_scores, **predictions}.items():
        entry = {
            "descriptor": name, "scope": "pooled_oof", "n_eyes": len(rows),
            "n_faces": len(by_face), **association(prediction, y),
        }
        draws = pd.DataFrame(association(prediction[ix], y[ix]) for ix in resamples)
        for metric in METRICS:
            entry[f"{metric}_ci_low"] = draws[metric].quantile(0.025)
            entry[f"{metric}_ci_high"] = draws[metric].quantile(0.975)
        pooled.append(entry)
    results = pd.concat([summary, per_fold, pd.DataFrame(pooled)], ignore_index=True)
    results["fold"] = results["fold"].astype("Int64")
    results["score_transform"] = results.descriptor.map({name: f"{sign:+d} × descriptor"
                                                         for name, sign in scores.items()}).fillna("predicted NME")
    results["target"] = "Landmark 1 annotation-based NME (% d_02)"
    return results


def plot_results(examples: dict[str, np.ndarray], counts: pd.DataFrame,
                 benchmark: pd.DataFrame, path: Path) -> None:
    fig = plt.figure(figsize=(12, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    for i, (name, heatmap) in enumerate(examples.items()):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(heatmap, vmin=0, vmax=1, cmap="magma")
        ax.set_title(name.replace("_", " "))
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1, :2])
    counts.pivot(index="channel", columns="regime", values="count")[list(REGIMES)].drop("all").plot.bar(
        stacked=True, ax=ax, color=["#167a69", "#e0a127", "#ad4873", "#5a65a7"],
    )
    ax.set(title="Observed FFHQ regimes", xlabel="Landmark channel", ylabel="Heatmaps")
    ax.legend([r.replace("_", " ") for r in REGIMES], fontsize=8)
    ax = fig.add_subplot(grid[1, 2:])
    pooled = benchmark[benchmark.scope.eq("pooled_oof") & benchmark.descriptor.str.startswith("ridge_")]
    x = np.arange(len(pooled))
    ax.vlines(x, pooled.spearman_rho_ci_low, pooled.spearman_rho_ci_high, color="#285d9f")
    ax.scatter(x, pooled.spearman_rho, color="#285d9f")
    ax.axhline(0, color="0.5", linestyle="--")
    ax.set(xticks=x, xticklabels=["Baseline", "+ Local", "+ Multimodal"],
           ylabel="Spearman ρ", title="Landmark 1 ablations (pooled OOF)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/processed/ffhq_landmark1_cohort.csv")
    parser.add_argument("--ffhq-dir", type=Path, default=ROOT / "data/raw/iris_confidence/ffhq")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    cohort = pd.read_csv(args.cohort, dtype={"face_id": str, "bucket": str})
    if not cohort.status.eq("evaluable").all() or not cohort.target_source.eq("annotation").all():
        raise ValueError("Expected the frozen evaluable, annotation-only FFHQ cohort")
    examples = controlled_maps()
    for expected, heatmap in examples.items():
        actual = describe_channel(heatmap)["regime"]
        if actual != expected:
            raise AssertionError(f"Controlled map {expected} classified as {actual}")
    desc = extract(cohort, args.ffhq_dir)
    counts = prevalence(desc)
    metrics = benchmark_landmark1(cohort, desc)
    tables = args.output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    counts.to_csv(tables / "task3_multimodal_regime_prevalence.csv", index=False)
    metrics.to_csv(tables / "task3_single_pass_descriptor_benchmark.csv", index=False)
    plot_results(examples, counts, metrics, args.output_dir / "figures/task3_single_pass_multimodal.png")
    print(counts.to_string(index=False))
    print(metrics.query("scope == 'fold_mean'")[["descriptor", *METRICS]].to_string(index=False))


if __name__ == "__main__":
    main()
