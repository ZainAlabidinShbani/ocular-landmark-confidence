"""Step 3: 5-Fold GroupKFold ML benchmark on open/ vs. closed/ (no subject leakage)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "open_closed_features.parquet"
TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "step3_ml_benchmark.csv"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "step3_ml_evaluation.png"

N_SPLITS = 5
ECE_BINS = 10
RANDOM_STATE = 42

GEOMETRY_FEATURES = [
    "r_iris_over_d02",
    "r_vert_over_d02",
    "r_horiz_over_d02",
    "r_vert_over_r_horiz",
    "err_geom_r_iris_pct",
    "err_geom_d02_pct",
]

HISTORICAL_HYBRID = "Hybrid_LightGBM_Unnormalized"
HISTORICAL_HYBRID_FEATURES = GEOMETRY_FEATURES + [
    "err_decode_r_iris_pct",
    "err_decode_d02_pct",
    "err_ere_r_iris_pct",
    "err_ere_d02_pct",
    "ere_1_px",
    "ere_mean_px",
    "entropy_1",
    "entropy_mean",
    "anisotropy_1",
    "pdr_1",
    "imc_1",
    "heatmap_energy_1",
    "heatmap_energy_mean",
]

# err_ere_d02_pct already represents 100 * ere_1_px / d_02.
NORMALIZED_HEATMAP_LENGTHS = {
    "ere_mean_px": "ere_mean_over_d02",
    "imc_1": "imc_1_over_d02",
}
HYBRID_FEATURES = [
    NORMALIZED_HEATMAP_LENGTHS.get(feature, feature)
    for feature in HISTORICAL_HYBRID_FEATURES
    if feature != "ere_1_px"
]

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLORS = {
    "FBX_Detector_Txt": "#7f7f7f",
    "FBX_Confidence_Threshold_c1": "#d95f02",
    "FBX_Confidence_Threshold_mean": "#e6ab02",
    "Heatmap_Energy_Baseline": "#7570b3",
    "Geometry_Only_LR": "#1b9e77",
    HISTORICAL_HYBRID: "#b45309",
    "Hybrid_LightGBM": "#2a78d6",
}


def normalized_hybrid_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build dimensionless hybrid inputs from the existing feature cache."""
    scale = df["d_02"]
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Inter-canthal distance d_02 must be finite and positive")
    normalized_lengths = {
        target: df[source] / scale
        for source, target in NORMALIZED_HEATMAP_LENGTHS.items()
    }
    return df.assign(**normalized_lengths)[HYBRID_FEATURES]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Binary Expected Calibration Error across equal-width probability bins on [0, 1]."""
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    targets = np.asarray(y_true, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (probs >= low) & (probs <= high if high == 1.0 else probs < high)
        if np.any(mask):
            ece += float(mask.mean() * abs(probs[mask].mean() - targets[mask].mean()))
    return float(ece)


def find_optimal_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Find the threshold on ``scores`` maximizing Youden's J (TPR - FPR) on training folds."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def compute_classification_metrics(
    name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, object]:
    """Compute all requested classification, ranking, calibration, and confusion metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")
    probs_clipped = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return {
        "model": name,
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, probs_clipped)),
        "brier_score": float(brier_score_loss(y_true, probs_clipped)),
        "ece": compute_ece(y_true, y_prob),
        "false_open_rate_fpr": fpr,
        "false_closed_rate_fnr": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def run_group_kfold_benchmark(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Evaluate all models with leak-free 5-fold GroupKFold grouped by subject_id."""
    assert set(df["split"].unique()) == {"open", "closed"}, f"Unexpected splits: {df['split'].unique()}"
    y = df["eye_state_gt"].to_numpy(dtype=int)
    groups = df["subject_id"].to_numpy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    hybrid_inputs = {
        HISTORICAL_HYBRID: df[HISTORICAL_HYBRID_FEATURES],
        "Hybrid_LightGBM": normalized_hybrid_features(df),
    }

    n = len(df)
    oof_preds: dict[str, np.ndarray] = {}
    oof_probs: dict[str, np.ndarray] = {}

    model_names = [
        "FBX_Detector_Txt",
        "FBX_Confidence_Threshold_c1",
        "FBX_Confidence_Threshold_mean",
        "Heatmap_Energy_Baseline",
        "Geometry_Only_LR",
        *hybrid_inputs,
    ]
    for name in model_names:
        oof_preds[name] = np.empty(n, dtype=int)
        oof_probs[name] = np.empty(n, dtype=float)

    # FBX_Detector_Txt is a static detector output (no fitting)
    txt_pred = df["eye_state_pred"].to_numpy(dtype=int)
    oof_preds["FBX_Detector_Txt"] = txt_pred
    oof_probs["FBX_Detector_Txt"] = txt_pred.astype(float)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, y, groups=groups)):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if not train_groups.isdisjoint(test_groups):
            raise AssertionError(f"Subject leakage detected in fold {fold_idx}")

        y_train = y[train_idx]

        # Confidence threshold baselines (raw conf in [0, 1] for calibration, train-tuned threshold for pred)
        for col, name in (("conf_1", "FBX_Confidence_Threshold_c1"), ("conf_mean", "FBX_Confidence_Threshold_mean")):
            scores_tr = df[col].iloc[train_idx].to_numpy(dtype=float)
            scores_te = df[col].iloc[test_idx].to_numpy(dtype=float)
            thresh = find_optimal_threshold(scores_tr, y_train)
            oof_probs[name][test_idx] = scores_te
            oof_preds[name][test_idx] = (scores_te >= thresh).astype(int)

        # Heatmap energy baseline: 1D logistic calibration fit on training fold
        e_tr = df[["heatmap_energy_1"]].iloc[train_idx].to_numpy(dtype=float)
        e_te = df[["heatmap_energy_1"]].iloc[test_idx].to_numpy(dtype=float)
        energy_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        energy_clf.fit(e_tr, y_train)
        oof_probs["Heatmap_Energy_Baseline"][test_idx] = energy_clf.predict_proba(e_te)[:, 1]
        oof_preds["Heatmap_Energy_Baseline"][test_idx] = energy_clf.predict(e_te)

        # Geometry-only Logistic Regression (scale-invariant geometry only)
        g_tr = df[GEOMETRY_FEATURES].iloc[train_idx].to_numpy(dtype=float)
        g_te = df[GEOMETRY_FEATURES].iloc[test_idx].to_numpy(dtype=float)
        geom_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        geom_clf.fit(g_tr, y_train)
        oof_probs["Geometry_Only_LR"][test_idx] = geom_clf.predict_proba(g_te)[:, 1]
        oof_preds["Geometry_Only_LR"][test_idx] = geom_clf.predict(g_te)

        # Compare the feature sets with identical subjects and hyperparameters.
        for name, features in hybrid_inputs.items():
            h_tr = features.iloc[train_idx]
            h_te = features.iloc[test_idx]
            lgbm = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=-1,
            )
            lgbm.fit(h_tr, y_train)
            oof_probs[name][test_idx] = lgbm.predict_proba(h_te)[:, 1]
            oof_preds[name][test_idx] = lgbm.predict(h_te)

    rows = [
        compute_classification_metrics(name, y, oof_preds[name], oof_probs[name])
        for name in model_names
    ]
    predictions = {name: (oof_preds[name], oof_probs[name]) for name in model_names}
    return pd.DataFrame(rows), predictions


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_evaluation(
    y_true: np.ndarray,
    metrics_df: pd.DataFrame,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot ROC curves, PR curves, and Confusion Matrices for all benchmarked models."""
    fig = plt.figure(figsize=(17, 12))
    gs = GridSpec(3, 8, figure=fig, height_ratios=[1.25, 0.9, 0.9], hspace=0.42, wspace=0.55)

    ax_roc = fig.add_subplot(gs[0, :4])
    ax_pr = fig.add_subplot(gs[0, 4:])

    for _, row in metrics_df.iterrows():
        name = str(row["model"])
        _, y_prob = predictions[name]
        color = MODEL_COLORS[name]
        if name == "FBX_Detector_Txt":
            # Single operating point + step curve
            fpr_pt = float(row["false_open_rate_fpr"])
            tpr_pt = float(row["recall_sensitivity"])
            prec_pt = float(row["precision"])
            ax_roc.scatter([fpr_pt], [tpr_pt], color=color, s=70, zorder=5,
                           label=f"{name} (AUC={row['roc_auc']:.3f})")
            ax_pr.scatter([tpr_pt], [prec_pt], color=color, s=70, zorder=5,
                          label=f"{name} (AP={row['pr_auc']:.3f})")
        else:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            ax_roc.plot(fpr, tpr, color=color, linewidth=2.0,
                        label=f"{name} (AUC={row['roc_auc']:.4f})")
            ax_pr.plot(rec, prec, color=color, linewidth=2.0,
                       label=f"{name} (AP={row['pr_auc']:.4f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1.0)
    ax_roc.set(xlabel="False Positive Rate (False-Open Rate)", ylabel="True Positive Rate (Recall)",
               title="5-Fold GroupKFold ROC Curves", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax_roc.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax_roc)

    baseline_pos = float(y_true.mean())
    ax_pr.axhline(baseline_pos, linestyle="--", color=MUTED, linewidth=1.0, label=f"Chance (pos={baseline_pos:.3f})")
    ax_pr.set(xlabel="Recall (Sensitivity)", ylabel="Precision",
              title="5-Fold GroupKFold Precision-Recall Curves", xlim=(-0.02, 1.02), ylim=(0.45, 1.02))
    ax_pr.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style(ax_pr)

    # Keep both hybrid confusion matrices on the same row.
    for idx, (_, row) in enumerate(metrics_df.iterrows()):
        name = str(row["model"])
        y_pred, _ = predictions[name]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        r = 1 + idx // 4
        c0 = (idx % 4) * 2
        ax_cm = fig.add_subplot(gs[r, c0:c0 + 2])
        ax_cm.imshow(cm, cmap="Blues", vmin=0, vmax=int(cm.max()))
        ax_cm.set_xticks([0, 1], ["Pred Closed (0)", "Pred Open (1)"], fontsize=8.5)
        ax_cm.set_yticks([0, 1], ["True Closed (0)", "True Open (1)"], fontsize=8.5)
        ax_cm.set_title(
            f"{name}\nAcc={row['accuracy']:.3f} | BalAcc={row['balanced_accuracy']:.3f} | MCC={row['mcc']:.3f}",
            fontsize=9.5, color=INK,
        )
        total_row = cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = 100.0 * val / max(1, int(total_row[i, 0]))
                txt_color = "white" if val > 0.55 * cm.max() else INK
                ax_cm.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=9, color=txt_color)

    fig.suptitle(
        "Step 3: Eye-State Classification Benchmark (5-Fold GroupKFold on open/ vs. closed/)",
        fontsize=13, color=INK, y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    processed_path: Path = PROCESSED_PATH,
    table_path: Path = TABLE_PATH,
    fig_path: Path = FIG_PATH,
) -> pd.DataFrame:
    df = pd.read_parquet(processed_path)
    metrics_df, predictions = run_group_kfold_benchmark(df)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(table_path, index=False)
    plot_evaluation(df["eye_state_gt"].to_numpy(dtype=int), metrics_df, predictions, fig_path)
    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-path", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--table-path", type=Path, default=TABLE_PATH)
    parser.add_argument("--fig-path", type=Path, default=FIG_PATH)
    args = parser.parse_args()

    metrics_df = run_benchmark(args.processed_path, args.table_path, args.fig_path)
    print(f"Saved benchmark table: {args.table_path}")
    print(f"Saved evaluation plot: {args.fig_path}\n")
    cols = [
        "model", "accuracy", "balanced_accuracy", "precision", "recall_sensitivity",
        "specificity", "f1_score", "mcc", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece",
    ]
    print(metrics_df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
