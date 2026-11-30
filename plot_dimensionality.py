#!/usr/bin/env python3
"""Plot PCA and L1/L2 regularization sensitivity results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

BASE = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / "ml_dimensionality_results"
BASELINE_PREDICTIONS_PATH = BASE / "ml_baseline_results" / "raw_ko_oof_predictions.csv"
METRICS_PATH = RESULTS_DIR / "dimensionality_metrics.csv"
FOLD_METRICS_PATH = RESULTS_DIR / "dimensionality_fold_metrics.csv"
OUTPUT_DIR = BASE / "Figurer" / "dimensionality_reduction"
TRAITS = ["Chemo", "Litho", "Auto", "Hetero", "Photo", "Organo"]
PCA_COMPONENTS = [16, 32, 64, 128, 256]
REGULARIZATION_C = [0.01, 0.1, 1.0, 10.0]
PENALTY_COLORS = {"L1": "#D55E00", "L2": "#0072B2"}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9DEE3",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(figure: plt.Figure, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(
            OUTPUT_DIR / f"{name}.{extension}",
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


def load_results() -> tuple[pd.DataFrame, pd.DataFrame, float, pd.DataFrame]:
    required_paths = [METRICS_PATH, FOLD_METRICS_PATH, BASELINE_PREDICTIONS_PATH]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing results; run compare_dimensionality.py first:\n" + "\n".join(missing))

    metrics = pd.read_csv(METRICS_PATH)
    folds = pd.read_csv(FOLD_METRICS_PATH)
    baseline = pd.read_csv(BASELINE_PREDICTIONS_PATH)
    baseline = baseline.loc[baseline["model"] == "LogisticRegression"]
    baseline_fold_rows = []
    for fold, fold_frame in baseline.groupby("fold", sort=True):
        baseline_fold_rows.append(
            float(
                np.mean(
                    [
                        matthews_corrcoef(
                            fold_frame[f"true__{trait}"],
                            fold_frame[f"pred__{trait}"],
                        )
                        for trait in TRAITS
                    ]
                )
            )
        )
    baseline_summary = pd.DataFrame(
        {"fold": sorted(baseline["fold"].unique()), "macro_mcc": baseline_fold_rows}
    )
    baseline_mean = float(
        np.mean(
            [
                matthews_corrcoef(
                    baseline[f"true__{trait}"],
                    baseline[f"pred__{trait}"],
                )
                for trait in TRAITS
            ]
        )
    )
    return metrics, folds, baseline_mean, baseline_summary


def plot_pca_sensitivity(folds: pd.DataFrame, baseline: pd.DataFrame) -> None:
    pca = folds.loc[folds["method"].str.startswith("PCA_")].copy()
    pca["components"] = pca["method"].str.removeprefix("PCA_").astype(int)
    summary = pca.groupby("components")["macro_mcc"].agg(["mean", "std"]).reindex(PCA_COMPONENTS)
    baseline_mean = float(baseline["macro_mcc"].mean())
    baseline_sd = float(baseline["macro_mcc"].std(ddof=1))

    figure, axis = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    axis.errorbar(
        summary.index,
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        linewidth=2,
        markersize=6,
        capsize=4,
        color="#009E73",
        label="PCA + logistic regression: mean fold MCC +/- SD",
    )
    axis.axhline(
        baseline_mean,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label=f"Raw-feature baseline ({baseline_mean:.3f})",
    )
    axis.fill_between(
        [min(PCA_COMPONENTS), max(PCA_COMPONENTS)],
        baseline_mean - baseline_sd,
        baseline_mean + baseline_sd,
        color="#666666",
        alpha=0.10,
        label="Baseline fold SD",
    )
    axis.set_xticks(PCA_COMPONENTS)
    axis.set_xlabel("PCA components retained")
    axis.set_ylabel("Macro MCC across six traits")
    axis.set_title("PCA dimensionality sensitivity", loc="left", weight="bold")
    axis.legend(frameon=False, loc="best")
    axis.grid(axis="x", visible=False)
    save_figure(figure, "01_pca_component_sensitivity")


def plot_regularization_sensitivity(folds: pd.DataFrame, baseline: pd.DataFrame) -> None:
    regularized = folds.loc[folds["method"].str.startswith("Logistic_")].copy()
    parsed = regularized["method"].str.extract(r"Logistic_(L1|L2)_C([0-9.]+)")
    regularized["penalty"] = parsed[0]
    regularized["C"] = parsed[1].astype(float)
    summary = (
        regularized.groupby(["penalty", "C"])["macro_mcc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    baseline_mean = float(baseline["macro_mcc"].mean())

    figure, axis = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    for penalty in ("L1", "L2"):
        penalty_rows = summary.loc[summary["penalty"] == penalty].sort_values("C")
        axis.errorbar(
            penalty_rows["C"],
            penalty_rows["mean"],
            yerr=penalty_rows["std"],
            marker="o",
            linewidth=1.8,
            markersize=5,
            capsize=4,
            color=PENALTY_COLORS[penalty],
            label=f"{penalty}: mean fold MCC +/- SD",
        )
    axis.axhline(
        baseline_mean,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label=f"Raw-feature baseline ({baseline_mean:.3f})",
    )
    axis.set_xscale("log")
    axis.set_xticks(REGULARIZATION_C, labels=[f"{value:g}" for value in REGULARIZATION_C])
    axis.set_xlabel("Logistic regression C (larger = weaker regularization)")
    axis.set_ylabel("Macro MCC across six traits")
    axis.set_title("L1 and L2 regularization sensitivity", loc="left", weight="bold")
    axis.legend(frameon=False, loc="best")
    axis.grid(axis="x", visible=False)
    save_figure(figure, "02_logistic_regularization_sensitivity")


def plot_fold_stability(folds: pd.DataFrame, baseline: pd.DataFrame) -> None:
    rows = folds.copy()
    baseline_rows = baseline.copy()
    baseline_rows["method"] = "Raw-feature baseline"
    rows = pd.concat([baseline_rows[["method", "fold", "macro_mcc"]], rows], ignore_index=True)
    order = ["Raw-feature baseline"]
    order.extend(f"PCA_{components}" for components in PCA_COMPONENTS)
    for penalty in ("L1", "L2"):
        order.extend(f"Logistic_{penalty}_C{c_value:g}" for c_value in REGULARIZATION_C)
    table = rows.pivot(index="method", columns="fold", values="macro_mcc").reindex(order)

    figure, axis = plt.subplots(figsize=(8.7, 6.2), layout="constrained")
    image = axis.imshow(table.to_numpy(), cmap="RdYlGn", vmin=-0.2, vmax=0.8, aspect="auto")
    axis.set_xticks(np.arange(len(table.columns)), labels=[f"Fold {fold}" for fold in table.columns])
    axis.set_yticks(np.arange(len(table.index)), labels=table.index)
    axis.set_title("Held-out fold macro MCC", loc="left", weight="bold")
    for row_index in range(len(table.index)):
        for column_index in range(len(table.columns)):
            value = table.iloc[row_index, column_index]
            if pd.notna(value):
                text_color = "white" if value < 0.05 or value > 0.58 else "#1E2933"
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.88, pad=0.03)
    colorbar.set_label("Macro MCC")
    save_figure(figure, "03_dimensionality_fold_stability")


def main() -> None:
    configure_style()
    _, folds, _, baseline = load_results()
    plot_pca_sensitivity(folds, baseline)
    plot_regularization_sensitivity(folds, baseline)
    plot_fold_stability(folds, baseline)
    print(f"Generated three dimensionality-reduction figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()