"""Evaluation tables and figures for the final model comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def combine_metric_tables(*tables):
    """Combine validation or test metric tables and rank by F1 score."""
    if not tables:
        raise ValueError("Provide at least one metrics table.")
    combined = pd.concat(tables, ignore_index=True)
    required = {"feature_set", "model", "split", "f1", "roc_auc"}
    if not required.issubset(combined.columns):
        raise ValueError(f"Each table needs these columns: {sorted(required)}")
    return combined.sort_values(
        by=["split", "f1", "roc_auc"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def save_confusion_matrix(model, X, y, model_name, output_path):
    """Save a labeled confusion matrix for one held-out evaluation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay.from_estimator(
        model,
        X,
        y,
        display_labels=["Human (0)", "AI-generated (1)"],
        cmap="Blues",
        values_format="d",
    )
    display.ax_.set_title(f"Confusion Matrix - {model_name}")
    display.figure_.tight_layout()
    display.figure_.savefig(output_path, dpi=160)
    plt.close(display.figure_)
    return output_path


def save_roc_curves(evaluations, output_path):
    """Save ROC curves for the supplied final model evaluations."""
    if not evaluations:
        raise ValueError("Provide at least one model evaluation.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    for name, model, X, y in evaluations:
        RocCurveDisplay.from_estimator(model, X, y, name=name, ax=axis)
    axis.set_title("ROC Curves on the Test Set")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def save_feature_importance_chart(model, data_dir, output_path, top_n=20):
    """Save the most influential positive and negative model features.

    Args:
        model: A fitted linear classifier with a coef_ attribute.
        data_dir: Project data directory containing combined_features.
        output_path: Destination PNG path.
        top_n: Number of positive and negative features to display.
    """
    import joblib
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    artifact = joblib.load(
        Path(data_dir) / "combined_features" / "transformers.joblib"
    )
    feature_names = list(artifact["vectorizer"].get_feature_names_out())
    feature_names.extend(list(artifact["style_columns"]))
    coefficients = np.asarray(model.coef_).ravel()

    if len(feature_names) != len(coefficients):
        raise ValueError("Feature names and model coefficients have different lengths.")

    order = np.argsort(np.abs(coefficients))[-top_n * 2:]
    values = coefficients[order]
    names = np.asarray(feature_names)[order]
    colors = ["#d95f02" if value > 0 else "#1b9e77" for value in values]

    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(names, values, color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title("Most influential TF-IDF and stylometric features")
    axis.set_xlabel("Linear SVM coefficient")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path
