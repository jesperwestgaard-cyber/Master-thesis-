#!/usr/bin/env python3
"""Plot the saved results from all current ML experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

BASE = Path(__file__).resolve().parent.parent
BASELINE_DIR = BASE / "ml_baseline_results"
FEATURE_DIR = BASE / "ml_feature_engineering_results"
TUNING_DIR = BASE / "ml_tuning_results_expanded"
PU_DIR = BASE / "ml_pu_results"
OUTPUT_DIR = BASE / "Figurer" / "ml_progress"

TRAITS = ["Chemo", "Litho", "Auto", "Hetero", "Photo", "Organo"]
MODEL_ORDER = ["LinearSVM", "LogisticRegression", "RandomForest", "XGBoost"]
MODEL_LABELS = {
    "LinearSVM": "Linear SVM",
    "LogisticRegression": "Logistic regression",
    "RandomForest": "Random forest",
    "XGBoost": "XGBoost",
    "TunedRandomForest": "Tuned random forest",
}
MODEL_COLORS = {
    "LinearSVM": "#0072B2",
    "LogisticRegression": "#D55E00",
    "RandomForest": "#009E73",
    "XGBoost": "#CC79A7",
    "TunedRandomForest": "#333333",
}
PU_METRICS = [
    ("p_vs_u_roc_auc", "ROC-AUC"),
    ("p_vs_u_average_precision", "Average precision"),
    ("known_positive_recall_at_top_10pct", "Known-positive recall at top 10%"),
]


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


def load_results() -> dict[str, pd.DataFrame]:
    paths = {
        "baseline_metrics": BASELINE_DIR / "raw_ko_baseline_metrics.csv",
        "baseline_predictions": BASELINE_DIR / "raw_ko_oof_predictions.csv",
        "variance_metrics": FEATURE_DIR / "ko_variance_filter_metrics.csv",
        "variance_predictions": FEATURE_DIR / "ko_variance_filter_oof_predictions.csv",
        "prevalence_metrics": FEATURE_DIR / "ko_prevalence_metrics.csv",
        "prevalence_predictions": FEATURE_DIR / "ko_prevalence_oof_predictions.csv",
        "tuning_metrics": TUNING_DIR / "random_forest_nested_cv_metrics.csv",
        "tuning_predictions": TUNING_DIR / "random_forest_nested_oof_predictions.csv",
        "tuning_search": TUNING_DIR / "random_forest_inner_search.csv",
        "tuning_selected": TUNING_DIR / "random_forest_selected_parameters.csv",
        "pu_metrics": PU_DIR / "pu_model_comparison_metrics.csv",
        "pu_scores": PU_DIR / "pu_model_comparison_oof_scores.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing experiment results:\n" + "\n".join(missing))
    return {name: pd.read_csv(path) for name, path in paths.items()}


def pretty_model(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def macro_mcc_for_rows(frame: pd.DataFrame) -> float:
    return float(
        np.mean(
            [
                matthews_corrcoef(frame[f"true__{trait}"], frame[f"pred__{trait}"])
                for trait in TRAITS
            ]
        )
    )


def fold_mcc_rows(
    frame: pd.DataFrame,
    group_columns: list[str],
    fold_column: str,
    label_for_group,
) -> list[dict[str, object]]:
    rows = []
    grouped = frame.groupby([*group_columns, fold_column], sort=False, dropna=False)
    for key, fold_frame in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        group_values = dict(zip(group_columns, key_values[:-1]))
        fold = int(key_values[-1])
        model = str(group_values["model"])
        rows.append(
            {
                "label": label_for_group(group_values, model),
                "model": model,
                "fold": fold,
                "macro_mcc": macro_mcc_for_rows(fold_frame),
            }
        )
    return rows


def make_fold_mcc_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = fold_mcc_rows(
        results["baseline_predictions"],
        ["model"],
        "fold",
        lambda values, model: f"Raw KO | {pretty_model(model)}",
    )
    rows.extend(
        fold_mcc_rows(
            results["variance_predictions"],
            ["model", "filter"],
            "fold",
            lambda values, model: f"Variance: {values['filter']} | {pretty_model(model)}",
        )
    )
    rows.extend(
        fold_mcc_rows(
            results["prevalence_predictions"],
            ["model", "min_prevalence_assemblies"],
            "fold",
            lambda values, model: (
                f"Prevalence >= {int(values['min_prevalence_assemblies'])} | "
                f"{pretty_model(model)}"
            ),
        )
    )

    tuned = results["tuning_predictions"].copy()
    tuned["model"] = "TunedRandomForest"
    rows.extend(
        fold_mcc_rows(
            tuned,
            ["model"],
            "outer_fold",
            lambda values, model: "Nested tuning | Tuned random forest",
        )
    )
    return pd.DataFrame(rows)


def make_macro_mcc_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, row in results["baseline_metrics"].query("trait == 'MACRO_AVERAGE'").iterrows():
        model = str(row["model"])
        rows.append(
            {
                "label": f"Raw KO | {pretty_model(model)}",
                "model": model,
                "category": 0,
                "mcc": float(row["mcc"]),
            }
        )

    for _, row in results["variance_metrics"].query("trait == 'MACRO_AVERAGE'").iterrows():
        model = str(row["model"])
        rows.append(
            {
                "label": f"Variance: {row['filter']} | {pretty_model(model)}",
                "model": model,
                "category": 1,
                "mcc": float(row["mcc"]),
            }
        )

    for _, row in results["prevalence_metrics"].query("trait == 'MACRO_AVERAGE'").iterrows():
        model = str(row["model"])
        cutoff = int(row["min_prevalence_assemblies"])
        rows.append(
            {
                "label": f"Prevalence >= {cutoff} | {pretty_model(model)}",
                "model": model,
                "category": 2,
                "mcc": float(row["mcc"]),
            }
        )

    for _, row in results["tuning_metrics"].query("trait == 'MACRO_AVERAGE'").iterrows():
        model = str(row["model"])
        rows.append(
            {
                "label": "Nested tuning | Tuned random forest",
                "model": model,
                "category": 3,
                "mcc": float(row["mcc"]),
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values(["category", "label"], kind="stable").reset_index(drop=True)


def plot_macro_mcc_overview(results: dict[str, pd.DataFrame]) -> None:
    scores = make_macro_mcc_table(results)
    figure_height = max(8.5, len(scores) * 0.27)
    figure, axis = plt.subplots(figsize=(11.5, figure_height), layout="constrained")
    positions = np.arange(len(scores))
    for model in [*MODEL_ORDER, "TunedRandomForest"]:
        subset = scores["model"] == model
        axis.scatter(
            scores.loc[subset, "mcc"],
            positions[subset],
            s=34,
            color=MODEL_COLORS[model],
            label=pretty_model(model),
            zorder=3,
        )
    for category in (1, 2, 3):
        boundary = np.flatnonzero(scores["category"].to_numpy() == category)[0] - 0.5
        axis.axhline(boundary, color="#AAB2BA", linewidth=0.8)
    axis.set_yticks(positions, labels=scores["label"])
    axis.invert_yaxis()
    axis.set_xlabel("Macro MCC across six traits (pooled out-of-fold predictions)")
    axis.set_title("Classification experiments: overall macro MCC", loc="left", weight="bold")
    axis.set_xlim(min(-0.05, scores["mcc"].min() - 0.04), max(0.9, scores["mcc"].max() + 0.06))
    axis.legend(frameon=False, ncols=3, loc="lower right")
    axis.grid(axis="y", visible=False)
    save_figure(figure, "01_classification_macro_mcc_overview")


def plot_fold_mcc_heatmap(results: dict[str, pd.DataFrame]) -> None:
    scores = make_fold_mcc_table(results)
    table = scores.pivot(index="label", columns="fold", values="macro_mcc")
    table = table.reindex(columns=sorted(table.columns))
    figure_height = max(8.0, len(table) * 0.24)
    figure, axis = plt.subplots(figsize=(9.0, figure_height), layout="constrained")
    image = axis.imshow(table.to_numpy(), cmap="RdYlGn", vmin=-0.2, vmax=0.8, aspect="auto")
    axis.set_xticks(np.arange(len(table.columns)), labels=[f"Fold {fold}" for fold in table.columns])
    axis.set_yticks(np.arange(len(table.index)), labels=table.index)
    axis.set_title("Macro MCC by held-out fold and experiment", loc="left", weight="bold")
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
                    fontsize=6,
                    color=text_color,
                )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.76, pad=0.02)
    colorbar.set_label("Mean MCC across six traits in this held-out fold")
    save_figure(figure, "02_classification_fold_macro_mcc")


def plot_feature_count_tradeoff(results: dict[str, pd.DataFrame]) -> None:
    records = []
    for source, category, setting_column in (
        ("variance_metrics", "Variance filter", "filter"),
        ("prevalence_metrics", "Minimum prevalence", "min_prevalence_assemblies"),
    ):
        macro = results[source].query("trait == 'MACRO_AVERAGE'")
        for _, row in macro.iterrows():
            model = str(row["model"])
            setting = row[setting_column]
            records.append(
                {
                    "category": category,
                    "setting": str(setting),
                    "model": model,
                    "mcc": float(row["mcc"]),
                    "features": float(row["mean_retained_kos"]),
                }
            )
    points = pd.DataFrame(records)
    figure, axis = plt.subplots(figsize=(9.2, 5.7), layout="constrained")
    markers = {"Variance filter": "o", "Minimum prevalence": "s"}
    for category, subset in points.groupby("category", sort=False):
        for model in MODEL_ORDER:
            model_points = subset.loc[subset["model"] == model]
            axis.scatter(
                model_points["features"],
                model_points["mcc"],
                marker=markers[category],
                s=48,
                color=MODEL_COLORS[model],
                alpha=0.78,
                label=f"{pretty_model(model)} ({category.lower()})",
            )
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.set_xlabel("Mean number of retained KO features")
    axis.set_ylabel("Macro MCC")
    axis.set_title("Feature filtering: retained-feature and score tradeoff", loc="left", weight="bold")
    axis.legend(unique.values(), unique.keys(), frameon=False, ncols=2, loc="best")
    axis.grid(axis="x", visible=False)
    save_figure(figure, "03_feature_count_vs_macro_mcc")


def plot_random_forest_search(results: dict[str, pd.DataFrame]) -> None:
    search = results["tuning_search"].copy()
    selected = results["tuning_selected"].copy()
    candidate_parameters = [
        "n_estimators",
        "max_depth",
        "max_features",
        "min_samples_leaf",
    ]
    candidates = search[[*candidate_parameters, "candidate"]].drop_duplicates(
        subset=candidate_parameters
    )
    selected = selected.merge(candidates, on=candidate_parameters)

    figure, axis = plt.subplots(figsize=(12.0, 5.8), layout="constrained")
    for fold in sorted(search["outer_fold"].unique()):
        fold_rows = search.loc[search["outer_fold"] == fold]
        axis.scatter(
            fold_rows["candidate"],
            fold_rows["inner_macro_mcc"],
            s=20,
            alpha=0.43,
            label=f"Outer fold {fold}",
        )
    means = search.groupby("candidate")["inner_macro_mcc"].mean()
    deviations = search.groupby("candidate")["inner_macro_mcc"].std().fillna(0)
    axis.errorbar(
        means.index,
        means.to_numpy(),
        yerr=deviations.to_numpy(),
        fmt="D",
        markersize=5,
        capsize=3,
        color="#111827",
        label="Mean +/- SD",
        zorder=4,
    )
    selected_rows = search.merge(
        selected[["outer_fold", *candidate_parameters]],
        on=["outer_fold", *candidate_parameters],
    )
    axis.scatter(
        selected_rows["candidate"],
        selected_rows["inner_macro_mcc"],
        marker="*",
        s=115,
        color="#E69F00",
        edgecolor="#333333",
        linewidth=0.5,
        label="Selected in outer fold",
        zorder=5,
    )
    axis.set_xlabel("Candidate configuration (ordered as evaluated)")
    axis.set_ylabel("Inner grouped-CV macro MCC")
    axis.set_title("Expanded Random Forest search", loc="left", weight="bold")
    axis.legend(frameon=False, ncols=3, loc="best")
    axis.grid(axis="x", visible=False)
    save_figure(figure, "04_random_forest_inner_search")


def pu_fold_metrics(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, fold), fold_frame in scores.groupby(["method", "outer_fold"], sort=False):
        trait_metrics = []
        for _, trait_frame in fold_frame.groupby("trait", sort=False):
            labels = (trait_frame["label_status"] == "P").to_numpy()
            ranked_scores = trait_frame["score"].to_numpy()
            trait_metrics.append(
                {
                    "roc_auc": roc_auc_score(labels, ranked_scores),
                    "average_precision": average_precision_score(labels, ranked_scores),
                }
            )
        rows.append(
            {
                "method": method,
                "outer_fold": int(fold),
                "roc_auc": float(np.mean([row["roc_auc"] for row in trait_metrics])),
                "average_precision": float(
                    np.mean([row["average_precision"] for row in trait_metrics])
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_pu_ranking_overview(results: dict[str, pd.DataFrame]) -> None:
    macro = results["pu_metrics"].query("trait == 'MACRO_AVERAGE'").copy()
    positions = np.arange(len(macro))
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 5.8), sharey=True, layout="constrained")
    for axis, (metric, label) in zip(axes, PU_METRICS):
        axis.barh(positions, macro[metric], color="#0072B2", height=0.68)
        axis.set_title(label, loc="left", weight="bold")
        axis.set_xlim(0, 1.0)
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", visible=True)
        for y_position, value in zip(positions, macro[metric]):
            axis.text(min(float(value) + 0.015, 0.96), y_position, f"{value:.3f}", va="center", fontsize=7)
    axes[0].set_yticks(positions, labels=macro["method"])
    axes[0].invert_yaxis()
    figure.suptitle("PU pilot: recorded-positive ranking metrics", x=0.02, ha="left", weight="bold")
    figure.text(
        0.02,
        -0.02,
        "P-vs-U metrics rank recorded positives against unlabeled samples; they are not classification MCC.",
        color="#666666",
        fontsize=8,
    )
    save_figure(figure, "05_pu_ranking_metrics")


def plot_pu_fold_progress(results: dict[str, pd.DataFrame]) -> None:
    fold_scores = pu_fold_metrics(results["pu_scores"])
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharex=True, layout="constrained")
    metric_names = [("roc_auc", "Macro ROC-AUC"), ("average_precision", "Macro average precision")]
    for axis, (metric, title) in zip(axes, metric_names):
        for method in fold_scores["method"].drop_duplicates():
            method_rows = fold_scores.loc[fold_scores["method"] == method].sort_values("outer_fold")
            axis.plot(
                method_rows["outer_fold"],
                method_rows[metric],
                marker="o",
                linewidth=1.5,
                markersize=4,
                label=method,
            )
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel("Held-out outer fold")
        axis.set_xticks(sorted(fold_scores["outer_fold"].unique()))
        axis.set_ylim(0, 1.02)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean across six traits")
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    figure.suptitle("PU pilot: fold-to-fold ranking performance", x=0.02, ha="left", weight="bold")
    save_figure(figure, "06_pu_fold_ranking_progress")


def main() -> None:
    configure_style()
    results = load_results()
    plot_macro_mcc_overview(results)
    plot_fold_mcc_heatmap(results)
    plot_feature_count_tradeoff(results)
    plot_random_forest_search(results)
    plot_pu_ranking_overview(results)
    plot_pu_fold_progress(results)
    print(f"Generated six experiment-progress figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()