#!/usr/bin/env python3
"""Plot feature-selection and nested Random Forest tuning results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FILTER_METRICS_PATH = BASE / "ml_feature_engineering_results" / "ko_variance_filter_metrics.csv"
RF_SEARCH_PATH = BASE / "ml_tuning_results" / "random_forest_inner_search.csv"
RF_SELECTED_PATH = BASE / "ml_tuning_results" / "random_forest_selected_parameters.csv"
OUTPUT_DIR = BASE / "Figurer" / "feature_engineering"

FILTER_ORDER = ["no_filter", "common_max95", "common_max90", "rare_min5", "rare5_common95"]
FILTER_LABELS = {
    "no_filter": "No filter",
    "common_max95": "Remove >95%",
    "common_max90": "Remove >90%",
    "rare_min5": "Keep prevalence >=5",
    "rare5_common95": "Combined",
}
MODEL_ORDER = ["LinearSVM", "LogisticRegression", "XGBoost", "RandomForest"]
MODEL_LABELS = {
    "LinearSVM": "Linear SVM",
    "LogisticRegression": "Logistic regression",
    "XGBoost": "XGBoost",
    "RandomForest": "Random forest",
}
MODEL_COLORS = {
    "LinearSVM": "#0072B2",
    "LogisticRegression": "#D55E00",
    "XGBoost": "#009E73",
    "RandomForest": "#CC79A7",
}
TRAIT_ORDER = ["Chemo", "Litho", "Auto", "Hetero", "Photo", "Organo"]
FILTERED_ORDER = ["common_max95", "common_max90", "rare_min5", "rare5_common95"]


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


def load_results():
    filter_metrics = pd.read_csv(FILTER_METRICS_PATH)
    rf_search = pd.read_csv(RF_SEARCH_PATH)
    selected = pd.read_csv(RF_SELECTED_PATH)
    expected_filters = set(FILTER_ORDER)
    if set(filter_metrics["filter"]) != expected_filters:
        raise ValueError("Feature-selection results do not contain the expected filter settings.")
    if set(filter_metrics["trait"]) < set(TRAIT_ORDER):
        raise ValueError("Feature-selection results are missing one or more trait metrics.")
    return filter_metrics, rf_search, selected


def plot_filter_metrics(metrics: pd.DataFrame) -> None:
    metric_specs = [
        ("precision", "Macro precision"),
        ("recall", "Macro recall"),
        ("mcc", "Macro MCC"),
    ]
    x_positions = np.arange(len(FILTER_ORDER))
    figure, axes = plt.subplots(3, 1, figsize=(9.2, 8.0), sharex=True, layout="constrained")

    for axis, (metric, title) in zip(axes, metric_specs):
        macro = metrics.loc[metrics["trait"] == "MACRO_AVERAGE"]
        for model in MODEL_ORDER:
            model_rows = macro.loc[macro["model"] == model].set_index("filter").loc[FILTER_ORDER]
            axis.plot(
                x_positions,
                model_rows[metric].to_numpy(),
                marker="o",
                linewidth=1.8,
                markersize=5,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        axis.set_ylabel(title)
        axis.set_ylim(0, 1)
        axis.set_yticks(np.arange(0, 1.01, 0.2))
        axis.grid(axis="x", visible=False)
        axis.grid(axis="y", visible=True)

    axes[0].set_title(
        "Feature filtering: macro-averaged out-of-fold scores",
        loc="left",
        weight="bold",
        pad=10,
    )
    axes[0].legend(frameon=False, ncols=2, loc="lower left")
    axes[-1].set_xticks(x_positions, labels=[FILTER_LABELS[name] for name in FILTER_ORDER])
    axes[-1].set_xlabel("Feature-selection rule (learned within each training fold)")
    save_figure(figure, "01_filter_macro_precision_recall_mcc")


def plot_retained_features(metrics: pd.DataFrame) -> None:
    macro = metrics.loc[metrics["trait"] == "MACRO_AVERAGE"]
    counts = (
        macro.groupby("filter", sort=False)["mean_retained_kos"]
        .mean()
        .reindex(FILTER_ORDER)
    )
    baseline = float(counts.loc["no_filter"])
    percentages = counts / baseline * 100
    x_positions = np.arange(len(FILTER_ORDER))
    colors = ["#66717E", "#56B4E9", "#009E73", "#E69F00", "#0072B2"]

    figure, axis = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    bars = axis.bar(x_positions, counts.to_numpy(), color=colors, width=0.66)
    axis.set_xticks(x_positions, labels=[FILTER_LABELS[name] for name in FILTER_ORDER])
    axis.set_ylabel("Mean retained KO features per training fold")
    axis.set_title("Feature count after filtering", loc="left", weight="bold", pad=12)
    axis.set_ylim(0, baseline * 1.18)
    axis.grid(axis="x", visible=False)
    axis.grid(axis="y", visible=True)
    for bar, count, percentage in zip(bars, counts, percentages):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + baseline * 0.025,
            f"{count:,.0f}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure(figure, "02_filter_retained_features")


def plot_trait_mcc_change(metrics: pd.DataFrame) -> None:
    trait_metrics = metrics.loc[metrics["trait"].isin(TRAIT_ORDER)]
    records = []
    for model in MODEL_ORDER:
        model_rows = trait_metrics.loc[trait_metrics["model"] == model]
        baseline = model_rows.loc[model_rows["filter"] == "no_filter"].set_index("trait")["mcc"]
        for filter_name in FILTERED_ORDER:
            filtered = model_rows.loc[model_rows["filter"] == filter_name].set_index("trait")["mcc"]
            for trait in TRAIT_ORDER:
                records.append(
                    {
                        "model": model,
                        "trait": trait,
                        "filter": filter_name,
                        "delta_mcc": float(filtered[trait] - baseline[trait]),
                    }
                )
    changes = pd.DataFrame(records)
    row_labels = [
        f"{MODEL_LABELS[model]} | {trait}"
        for model in MODEL_ORDER
        for trait in TRAIT_ORDER
    ]
    matrix = np.array(
        [
            [
                changes.loc[
                    (changes["model"] == model)
                    & (changes["trait"] == trait)
                    & (changes["filter"] == filter_name),
                    "delta_mcc",
                ].iloc[0]
                for filter_name in FILTERED_ORDER
            ]
            for model in MODEL_ORDER
            for trait in TRAIT_ORDER
        ]
    )

    limit = max(float(np.abs(matrix).max()), 0.01)
    figure, axis = plt.subplots(figsize=(8.6, 9.2), layout="constrained")
    image = axis.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(np.arange(len(FILTERED_ORDER)), labels=[FILTER_LABELS[name] for name in FILTERED_ORDER])
    axis.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    axis.set_title("Change in trait-level MCC relative to no filtering", loc="left", weight="bold", pad=12)
    for model_index in range(1, len(MODEL_ORDER)):
        axis.axhline(model_index * len(TRAIT_ORDER) - 0.5, color="white", linewidth=1.5)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            text_color = "white" if abs(value) > limit * 0.56 else "#1E2933"
            axis.text(
                column_index,
                row_index,
                f"{value:+.3f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.8, pad=0.03)
    colorbar.set_label("MCC change (positive = improvement)")
    save_figure(figure, "03_filter_trait_mcc_change")


def plot_rf_search(search: pd.DataFrame, selected: pd.DataFrame) -> None:
    search = search.copy()
    search["candidate_label"] = search.apply(
        lambda row: f"max_features={row['max_features']}, leaf={int(row['min_samples_leaf'])}",
        axis=1,
    )
    candidates = list(dict.fromkeys(search["candidate_label"]))
    x_positions = np.arange(len(candidates))
    offsets = np.linspace(-0.13, 0.13, search["outer_fold"].nunique())
    figure, axis = plt.subplots(figsize=(9.0, 5.0), layout="constrained")

    for fold_index, fold in enumerate(sorted(search["outer_fold"].unique())):
        fold_rows = search.loc[search["outer_fold"] == fold].set_index("candidate_label").loc[candidates]
        axis.scatter(
            x_positions + offsets[fold_index],
            fold_rows["inner_macro_mcc"],
            s=38,
            alpha=0.7,
            label=f"Outer fold {fold}",
        )

    means = search.groupby("candidate_label", sort=False)["inner_macro_mcc"].mean().reindex(candidates)
    standard_deviations = search.groupby("candidate_label", sort=False)["inner_macro_mcc"].std().reindex(candidates)
    axis.errorbar(
        x_positions,
        means,
        yerr=standard_deviations,
        fmt="D",
        markersize=7,
        capsize=4,
        color="#111827",
        label="Mean ± SD",
        zorder=4,
    )

    selected_lookup = {
        f"max_features={row['max_features']}, leaf={int(row['min_samples_leaf'])}"
        for _, row in selected.iterrows()
    }
    for x_position, candidate in zip(x_positions, candidates):
        if candidate in selected_lookup:
            axis.axvspan(x_position - 0.42, x_position + 0.42, color="#009E73", alpha=0.10)

    axis.set_xticks(x_positions, labels=candidates, rotation=15, ha="right")
    axis.set_ylabel("Inner grouped-CV macro MCC")
    axis.set_title("Random Forest hyperparameter search", loc="left", weight="bold", pad=12)
    axis.text(
        0,
        1.02,
        "Green shading marks settings selected in outer folds; evaluation remains on held-out outer folds.",
        transform=axis.transAxes,
        color="#666666",
        fontsize=8,
    )
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False, ncols=3, loc="best")
    save_figure(figure, "04_random_forest_nested_search")


def main() -> None:
    configure_style()
    filter_metrics, rf_search, selected = load_results()
    plot_filter_metrics(filter_metrics)
    plot_retained_features(filter_metrics)
    plot_trait_mcc_change(filter_metrics)
    plot_rf_search(rf_search, selected)
    print(f"Generated four figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()