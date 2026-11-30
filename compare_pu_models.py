#!/usr/bin/env python3
"""Compare PU-bagged and supervised baseline learners with grouped CV."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from compare_ml_baselines import (
    N_SPLITS,
    RANDOM_STATE,
    build_models,
    grouped_multilabel_folds,
    load_aligned_matrices,
)

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "ml_pu_results"
# A compact pilot; increase after identifying promising model/trait pairs.
N_BAGS = 2
TOP_FRACTION = 0.10
MODEL_NAMES = ("LogisticRegression", "LinearSVM", "RandomForest", "XGBoost")


def build_model(model_name: str, random_state: int):
    model = build_models()[model_name]
    if model_name == "RandomForest":
        model.set_params(n_estimators=100)
    elif model_name == "XGBoost":
        model.set_params(estimator__n_estimators=100)
    random_state_parameters = {
        name: random_state
        for name in model.get_params(deep=True)
        if name == "random_state" or name.endswith("__random_state")
    }
    model.set_params(**random_state_parameters)
    return model


def ranking_scores(model, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return probabilities[:, 1] if probabilities.ndim == 2 else probabilities
    scores = model.decision_function(features)
    return scores[:, 1] if scores.ndim == 2 else scores


def summarize_fold(
    recorded_positive: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    top_count = max(1, int(np.ceil(TOP_FRACTION * len(scores))))
    top_indices = np.argsort(scores)[-top_count:]
    positives_in_top = int(recorded_positive[top_indices].sum())
    return {
        "p_vs_u_roc_auc": float(roc_auc_score(recorded_positive, scores)),
        "p_vs_u_average_precision": float(
            average_precision_score(recorded_positive, scores)
        ),
        "known_positive_recall_at_top_10pct": positives_in_top
        / int(recorded_positive.sum()),
        "recorded_positive_fraction_at_top_10pct": positives_in_top / top_count,
    }


def main() -> None:
    x, y, groups, samples, _, target_columns = load_aligned_matrices()
    folds = grouped_multilabel_folds(y, groups, n_splits=N_SPLITS)
    methods = {
        f"PUbagging_{model_name}": {trait: [] for trait in target_columns}
        for model_name in MODEL_NAMES
    }
    methods.update(
        {
            f"Supervised_{model_name}": {trait: [] for trait in target_columns}
            for model_name in MODEL_NAMES
        }
    )
    out_of_fold_scores = {
        method: np.zeros(y.shape, dtype=float) for method in methods
    }
    fold_by_sample = np.zeros(len(samples), dtype=np.uint8)

    for fold_number, (train_indices, test_indices) in enumerate(folds, start=1):
        fold_by_sample[test_indices] = fold_number
        x_train = x[train_indices]
        x_test = x[test_indices]
        y_train = y[train_indices]

        for trait_index, trait in enumerate(target_columns):
            observed_train = y_train[:, trait_index].astype(bool)
            positive_indices = np.flatnonzero(observed_train)
            unlabeled_indices = np.flatnonzero(~observed_train)
            if not len(positive_indices) or not len(unlabeled_indices):
                raise ValueError(f"Fold {fold_number} has an empty P or U set for {trait}.")

            for model_index, model_name in enumerate(MODEL_NAMES):
                supervised_name = f"Supervised_{model_name}"
                supervised = build_model(
                    model_name,
                    RANDOM_STATE + fold_number * 100 + trait_index,
                )
                supervised.fit(x_train, y_train[:, trait_index])
                supervised_scores = ranking_scores(supervised, x_test)
                out_of_fold_scores[supervised_name][test_indices, trait_index] = (
                    supervised_scores
                )
                methods[supervised_name][trait].append(
                    summarize_fold(y[test_indices, trait_index].astype(bool), supervised_scores)
                )

                pu_name = f"PUbagging_{model_name}"
                sample_size = min(len(positive_indices), len(unlabeled_indices))
                pu_scores = np.zeros(len(test_indices), dtype=float)
                for bag_number in range(N_BAGS):
                    seed = (
                        RANDOM_STATE
                        + 10_000 * fold_number
                        + 1_000 * trait_index
                        + 100 * model_index
                        + bag_number
                    )
                    rng = np.random.default_rng(seed)
                    sampled_unlabeled = rng.choice(
                        unlabeled_indices,
                        size=sample_size,
                        replace=False,
                    )
                    bag_indices = np.concatenate((positive_indices, sampled_unlabeled))
                    bag_targets = np.concatenate(
                        (
                            np.ones(len(positive_indices), dtype=np.uint8),
                            np.zeros(sample_size, dtype=np.uint8),
                        )
                    )
                    estimator = build_model(model_name, seed)
                    estimator.fit(x_train[bag_indices], bag_targets)
                    pu_scores += ranking_scores(estimator, x_test)

                pu_scores /= N_BAGS
                out_of_fold_scores[pu_name][test_indices, trait_index] = pu_scores
                methods[pu_name][trait].append(
                    summarize_fold(y[test_indices, trait_index].astype(bool), pu_scores)
                )

        print(f"Fold {fold_number}/{N_SPLITS} complete", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / "pu_model_comparison_metrics.csv"
    scores_path = OUTPUT_DIR / "pu_model_comparison_oof_scores.csv"
    metric_fields = [
        "method",
        "trait",
        "p_vs_u_roc_auc",
        "p_vs_u_average_precision",
        "known_positive_recall_at_top_10pct",
        "recorded_positive_fraction_at_top_10pct",
    ]
    metric_rows = []
    for method, trait_metrics in methods.items():
        model_rows = []
        for trait in target_columns:
            fold_rows = trait_metrics[trait]
            row = {
                "method": method,
                "trait": trait,
                **{
                    metric: float(np.mean([fold_row[metric] for fold_row in fold_rows]))
                    for metric in fold_rows[0]
                },
            }
            metric_rows.append(row)
            model_rows.append(row)
        metric_rows.append(
            {
                "method": method,
                "trait": "MACRO_AVERAGE",
                **{
                    metric: float(np.mean([row[metric] for row in model_rows]))
                    for metric in (
                        "p_vs_u_roc_auc",
                        "p_vs_u_average_precision",
                        "known_positive_recall_at_top_10pct",
                        "recorded_positive_fraction_at_top_10pct",
                    )
                },
            }
        )

    with metrics_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(metric_rows)

    with scores_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "method",
                "sample",
                "assembly",
                "outer_fold",
                "trait",
                "label_status",
                "score",
            ],
        )
        writer.writeheader()
        for method, method_scores in out_of_fold_scores.items():
            for sample_index, sample in enumerate(samples):
                for trait_index, trait in enumerate(target_columns):
                    writer.writerow(
                        {
                            "method": method,
                            "sample": sample,
                            "assembly": groups[sample_index],
                            "outer_fold": int(fold_by_sample[sample_index]),
                            "trait": trait,
                            "label_status": "P" if y[sample_index, trait_index] else "U",
                            "score": method_scores[sample_index, trait_index],
                        }
                    )

    print(f"Grouped PU comparison complete: {len(samples)} samples, {len(target_columns)} traits.")
    print(f"Metrics: {metrics_path}")
    print(f"Out-of-fold scores: {scores_path}")
    print("P-vs-U metrics describe recorded-label ranking, not biological classification.")


if __name__ == "__main__":
    main()