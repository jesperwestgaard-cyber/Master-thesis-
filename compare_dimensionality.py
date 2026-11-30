#!/usr/bin/env python3
"""Compare PCA and logistic regularization with assembly-grouped CV."""

import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from compare_ml_baselines import (
    N_SPLITS,
    RANDOM_STATE,
    build_models,
    grouped_multilabel_folds,
    load_aligned_matrices,
    score_predictions,
)

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "ml_dimensionality_results"
PCA_COMPONENTS = (16, 32, 64, 128, 256)
REGULARIZATION_C = (0.01, 0.1, 1.0, 10.0)
TRAIT_NAMES = ("Chemo", "Litho", "Auto", "Hetero", "Photo", "Organo")


def build_experiments():
    experiments = {}
    for components in PCA_COMPONENTS:
        experiments[f"PCA_{components}"] = make_pipeline(
            PCA(
                n_components=components,
                svd_solver="randomized",
                random_state=RANDOM_STATE,
            ),
            build_models()["LogisticRegression"],
        )

    for penalty in ("l1", "l2"):
        for c_value in REGULARIZATION_C:
            method = f"Logistic_{penalty.upper()}_C{c_value:g}"
            experiments[method] = OneVsRestClassifier(
                LogisticRegression(
                    penalty=penalty,
                    solver="liblinear",
                    C=c_value,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
                n_jobs=1,
            )
    return experiments


def main() -> None:
    x, y, groups, samples, ko_columns, target_columns = load_aligned_matrices()
    if target_columns != list(TRAIT_NAMES):
        raise ValueError(f"Unexpected target columns: {target_columns}")
    folds = grouped_multilabel_folds(y, groups, n_splits=N_SPLITS)
    experiments = build_experiments()
    metric_rows = []
    fold_metric_rows = []
    prediction_rows = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for method, estimator in experiments.items():
        print(f"Training {method} with {N_SPLITS}-fold assembly-grouped CV...", flush=True)
        predictions = np.zeros_like(y)

        for fold_number, (train_indices, test_indices) in enumerate(folds, start=1):
            train_groups = groups[train_indices]
            test_groups = groups[test_indices]
            if set(train_groups) & set(test_groups):
                raise ValueError(f"Assembly leakage detected in fold {fold_number}.")

            estimator.fit(x[train_indices], y[train_indices])
            predictions[test_indices] = estimator.predict(x[test_indices]).astype(np.uint8)

            trait_fold_scores = [
                score_predictions(
                    method,
                    trait,
                    y[test_indices, trait_index],
                    predictions[test_indices, trait_index],
                )
                for trait_index, trait in enumerate(target_columns)
            ]
            fold_metric_rows.append(
                {
                    "method": method,
                    "fold": fold_number,
                    "macro_mcc": float(np.mean([row["mcc"] for row in trait_fold_scores])),
                    "test_samples": len(test_indices),
                    "test_assemblies": len(np.unique(test_groups)),
                }
            )
            print(f"  fold {fold_number}/{N_SPLITS} complete", flush=True)

        trait_scores = [
            score_predictions(
                method,
                trait,
                y[:, trait_index],
                predictions[:, trait_index],
            )
            for trait_index, trait in enumerate(target_columns)
        ]
        metric_rows.extend(trait_scores)
        metric_rows.append(
            {
                "model": method,
                "trait": "MACRO_AVERAGE",
                **{
                    metric: float(np.mean([row[metric] for row in trait_scores]))
                    for metric in ("precision", "recall", "accuracy", "mcc")
                },
            }
        )

        sample_to_fold = {
            index: fold_number
            for fold_number, (_, test_indices) in enumerate(folds, start=1)
            for index in test_indices
        }
        for sample_index, sample in enumerate(samples):
            row = {
                "method": method,
                "sample": sample,
                "assembly": groups[sample_index],
                "fold": sample_to_fold[sample_index],
            }
            for trait_index, trait in enumerate(target_columns):
                row[f"true__{trait}"] = y[sample_index, trait_index]
                row[f"pred__{trait}"] = predictions[sample_index, trait_index]
            prediction_rows.append(row)

    metrics_path = OUTPUT_DIR / "dimensionality_metrics.csv"
    fold_metrics_path = OUTPUT_DIR / "dimensionality_fold_metrics.csv"
    predictions_path = OUTPUT_DIR / "dimensionality_oof_predictions.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["model", "trait", "precision", "recall", "accuracy", "mcc"],
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    with fold_metrics_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["method", "fold", "macro_mcc", "test_samples", "test_assemblies"],
        )
        writer.writeheader()
        writer.writerows(fold_metric_rows)

    prediction_columns = ["method", "sample", "assembly", "fold"] + [
        column
        for trait in target_columns
        for column in (f"true__{trait}", f"pred__{trait}")
    ]
    with predictions_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=prediction_columns)
        writer.writeheader()
        writer.writerows(prediction_rows)

    print(f"Samples: {len(samples)}; assemblies: {len(np.unique(groups))}; KOs: {len(ko_columns)}")
    print(f"Metrics: {metrics_path}")
    print(f"Fold metrics: {fold_metrics_path}")
    print(f"Out-of-fold predictions: {predictions_path}")


if __name__ == "__main__":
    main()