"""Reusable visualizations for model evaluation and exploratory analysis."""

from pathlib import Path
from typing import Sequence, Tuple, Union

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


PathLike = Union[str, Path]


def save_word_count_plot(
    counts: pd.DataFrame,
    output_path: PathLike,
    title: str = "Training Text Word Counts",
) -> Path:
    """Save a word-count plot from a data frame with class and count columns."""
    required = {"label", "word_count"}
    if not required.issubset(counts.columns):
        raise ValueError(f"Expected columns: {sorted(required)}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    for label, group in counts.groupby("label"):
        axis.hist(group["word_count"], bins=30, alpha=0.6, label=str(label))
    axis.set_title(title)
    axis.set_xlabel("Word count")
    axis.set_ylabel("Number of texts")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def save_confusion_matrix(
    model: object,
    features: object,
    labels: object,
    title: str,
    output_path: PathLike,
) -> Path:
    """Save a labeled confusion matrix for a fitted classifier."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay.from_estimator(
        model,
        features,
        labels,
        display_labels=["Human (0)", "AI-generated (1)"],
        cmap="Blues",
        values_format="d",
    )
    display.ax_.set_title(title)
    display.figure_.tight_layout()
    display.figure_.savefig(output, dpi=160)
    plt.close(display.figure_)
    return output


def save_roc_curves(
    evaluations: Sequence[Tuple[str, object, object, object]],
    output_path: PathLike,
) -> Path:
    """Save ROC curves from tuples of name, model, features, and labels."""
    if not evaluations:
        raise ValueError("At least one evaluation is required.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    for name, model, features, labels in evaluations:
        RocCurveDisplay.from_estimator(model, features, labels, name=name, ax=axis)
    axis.set_title("ROC Curves on the Test Set")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output
