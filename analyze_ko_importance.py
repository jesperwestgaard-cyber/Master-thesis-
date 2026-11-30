#!/usr/bin/env python3
"""Rank KO features for each trophic trait using grouped-CV logistic coefficients."""

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.linear_model import LogisticRegression

from compare_ml_baselines import (
    N_SPLITS,
    RANDOM_STATE,
    grouped_multilabel_folds,
    load_aligned_matrices,
)

BASE = Path(__file__).resolve().parent.parent
KO_LIST_PATH = BASE / "kofam_database" / "ko_list"
OUTPUT_DIR = BASE / "ml_feature_importance_results"
TOP_N = 10
TRAIT_ORDER = ["Chemo", "Litho", "Auto", "Hetero", "Photo", "Organo"]
COLORS = {"positive": "#0072B2", "negative": "#D55E00", "gray": "#666666"}


def load_ko_definitions() -> dict[str, str]:
    """Map K numbers to the function descriptions in the local KOfam table."""
    definitions = {}
    with KO_LIST_PATH.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, delimiter="\t")
        for row in reader:
            ko = row.get("knum", "").strip()
            definition = row.get("definition", "").strip()
            if ko and definition:
                definitions[ko] = definition
    return definitions


def fit_fold_coefficients(x, y, folds) -> np.ndarray:
    """Fit the baseline logistic model on each grouped training fold."""
    coefficients = np.zeros((len(folds), y.shape[1], x.shape[1]), dtype=float)
    for fold_index, (train_indices, _) in enumerate(folds):
        for target_index in range(y.shape[1]):
            model = LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
            model.fit(x[train_indices], y[train_indices, target_index])
            coefficients[fold_index, target_index] = model.coef_[0]
    return coefficients


def build_importance_table(
    coefficients: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ko_columns: list[str],
    target_columns: list[str],
    definitions: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for target_index, trait in enumerate(target_columns):
        fold_coefficients = coefficients[:, target_index, :]
        mean_coefficients = fold_coefficients.mean(axis=0)
        absolute_coefficients = np.abs(fold_coefficients)
        mean_absolute = absolute_coefficients.mean(axis=0)
        std_absolute = absolute_coefficients.std(axis=0, ddof=1)
        directions = np.sign(fold_coefficients)
        dominant_direction = np.sign(mean_coefficients)
        direction_consistency = np.mean(
            (directions == dominant_direction[None, :]) & (directions != 0), axis=0
        )
        feature_counts = x.sum(axis=0)
        positive_feature_counts = x[y[:, target_index] == 1].sum(axis=0)

        for feature_index, ko in enumerate(ko_columns):
            rows.append(
                {
                    "trait": trait,
                    "ko": ko,
                    "definition": definitions.get(ko, "Unknown KO function"),
                    "importance_rank": 0,
                    "mean_absolute_coefficient": mean_absolute[feature_index],
                    "mean_coefficient": mean_coefficients[feature_index],
                    "std_absolute_coefficient": std_absolute[feature_index],
                    "fold_direction_consistency": direction_consistency[feature_index],
                    "direction": (
                        "positive" if mean_coefficients[feature_index] >= 0 else "negative"
                    ),
                    "samples_with_ko": int(feature_counts[feature_index]),
                    "positive_trait_samples_with_ko": int(
                        positive_feature_counts[feature_index]
                    ),
                    "trait_positive_samples": int(y[:, target_index].sum()),
                }
            )

    table = pd.DataFrame(rows)
    table["importance_rank"] = table.groupby("trait")[
        "mean_absolute_coefficient"
    ].rank(method="first", ascending=False).astype(int)
    return table.sort_values(["trait", "importance_rank"]).reset_index(drop=True)


def save_importance_plot(table: pd.DataFrame) -> None:
    available_traits = table["trait"].drop_duplicates().tolist()
    traits = [trait for trait in TRAIT_ORDER if trait in available_traits]
    traits.extend(trait for trait in available_traits if trait not in TRAIT_ORDER)
    figure, axes = plt.subplots(2, 3, figsize=(18, 12), layout="constrained")

    for axis, trait in zip(axes.flat, traits):
        top = table.loc[table["trait"] == trait].nsmallest(TOP_N, "importance_rank")
        top = top.sort_values("mean_absolute_coefficient", ascending=True)
        labels = [
            f"{ko}  {textwrap.shorten(definition, width=38, placeholder='...')}"
            for ko, definition in zip(top["ko"], top["definition"])
        ]
        colors = [COLORS[direction] for direction in top["direction"]]
        bars = axis.barh(labels, top["mean_absolute_coefficient"], color=colors, height=0.72)
        axis.set_title(trait, loc="left", weight="bold", fontsize=13)
        axis.set_xlabel("Mean absolute coefficient across folds")
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", visible=True, color="#D9DEE3", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelsize=8)
        for bar, value in zip(bars, top["mean_absolute_coefficient"]):
            axis.text(
                value + max(top["mean_absolute_coefficient"].max() * 0.015, 0.001),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}",
                va="center",
                fontsize=8,
            )

    for axis in axes.flat[len(traits) :]:
        axis.set_visible(False)

    figure.suptitle(
        "KO features most predictive of trophic traits\n"
        "Class-balanced logistic regression; five-fold assembly-grouped CV; predictive, not causal",
        x=0.01,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.legend(
        handles=[
            Patch(facecolor=COLORS["positive"], label="Positive coefficient"),
            Patch(facecolor=COLORS["negative"], label="Negative coefficient"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(
            OUTPUT_DIR / f"ko_importance_top{TOP_N}.{extension}",
            bbox_inches="tight",
            facecolor="white",
            dpi=300,
        )
    plt.close(figure)


def main() -> None:
    x, y, groups, _, ko_columns, target_columns = load_aligned_matrices()
    folds = grouped_multilabel_folds(y, groups, N_SPLITS)
    coefficients = fit_fold_coefficients(x, y, folds)
    table = build_importance_table(
        coefficients,
        x,
        y,
        ko_columns,
        target_columns,
        load_ko_definitions(),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "ko_feature_importance.csv"
    table.to_csv(csv_path, index=False)
    save_importance_plot(table)

    print(f"Feature importance table: {csv_path}")
    print(f"Top {TOP_N} figure: {OUTPUT_DIR / f'ko_importance_top{TOP_N}.png'}")
    for trait in target_columns:
        top = table.loc[table["trait"] == trait].iloc[0]
        print(
            f"{trait}: {top['ko']} | {top['definition']} "
            f"(mean |coefficient|={top['mean_absolute_coefficient']:.3f}, "
            f"present in {top['samples_with_ko']} samples)"
        )


if __name__ == "__main__":
    main()