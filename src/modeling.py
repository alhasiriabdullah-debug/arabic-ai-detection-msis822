"""Train and evaluate traditional classifiers for the Arabic text project."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def build_candidate_models(random_state=42):
    """Return three traditional classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        ),
        "linear_svm": LinearSVC(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ),
        "naive_bayes": MultinomialNB(),
    }


def _score(model, X):
    """Return a score for ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_models(models, X, y, split_name):
    """Evaluate fitted models and return one row per model."""
    y = np.asarray(y)
    rows = []
    for name, model in models.items():
        predicted = model.predict(X)
        rows.append({
            "model": name,
            "split": split_name,
            "accuracy": accuracy_score(y, predicted),
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "f1": f1_score(y, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y, _score(model, X)),
        })
    return pd.DataFrame(rows, columns=["model", "split", *METRIC_COLUMNS])


def train_and_evaluate(
    X_train,
    y_train,
    X_validation,
    y_validation,
    feature_set,
    output_dir=None,
    random_state=42,
):
    """Fit candidates and compare them on validation data only."""
    models = build_candidate_models(random_state=random_state)
    for model in models.values():
        model.fit(X_train, y_train)

    results = evaluate_models(models, X_validation, y_validation, "validation")
    results.insert(0, "feature_set", feature_set)

    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / f"{feature_set}_validation_metrics.csv", index=False)
        joblib.dump(models, folder / f"{feature_set}_models.joblib")

    return models, results


def select_best_model(results, metric="f1"):
    """Select the best model using validation results only."""
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"metric must be one of {METRIC_COLUMNS}")
    if results.empty or "model" not in results.columns or metric not in results.columns:
        raise ValueError("results must contain model and metric columns")

    best_row = results.sort_values(
        by=[metric, "roc_auc", "model"],
        ascending=[False, False, True],
    ).iloc[0]
    return str(best_row["model"])


def evaluate_selected_model(model, model_name, X_test, y_test, feature_set):
    """Evaluate the selected validation model once on the held-out test set."""
    results = evaluate_models({model_name: model}, X_test, y_test, "test")
    results.insert(0, "feature_set", feature_set)
    return results

def train_bert_and_evaluate(
    X_train,
    y_train,
    X_validation,
    y_validation,
    output_dir=None,
    random_state=42,
):
    """Train classifiers that accept dense BERT embeddings."""
    models = {
        "bert_logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        ),
        "bert_linear_svm": LinearSVC(
            class_weight="balanced",
            dual=False,
            max_iter=10000,
            random_state=random_state,
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    results = evaluate_models(
        models, X_validation, y_validation, "validation"
    )
    results.insert(0, "feature_set", "bert")

    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / "bert_validation_metrics.csv", index=False)
        joblib.dump(models, folder / "bert_models.joblib")

    return models, results
