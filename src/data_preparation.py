"""Data loading and validation functions for the Arabic text project."""

from pathlib import Path
from typing import Iterable, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse


PathLike = Union[str, Path]
SplitFrames = Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def load_processed_splits(data_dir: PathLike) -> SplitFrames:
    """Load the three stemmed processed data splits.

    Args:
        data_dir: Project data/processed directory.

    Returns:
        Training, validation, and test data frames in that order.
    """
    folder = Path(data_dir)
    frames = tuple(
        pd.read_parquet(folder / f"{name}_stemmed.parquet")
        for name in ("train", "validation", "test")
    )
    return frames  # type: ignore[return-value]


def validate_split(frame: pd.DataFrame, split_name: str) -> None:
    """Validate basic columns and split label for one data frame."""
    required = {"text_raw", "text_normalized", "label", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{split_name} is missing columns: {sorted(missing)}")
    if not frame["split"].eq(split_name).all():
        raise ValueError(f"{split_name} contains rows from another split.")
    if frame["text_raw"].isna().any() or frame["label"].isna().any():
        raise ValueError(f"{split_name} contains missing text or labels.")


def validate_splits(splits: SplitFrames) -> None:
    """Validate training, validation, and test frames together."""
    for frame, name in zip(splits, ("train", "validation", "test")):
        validate_split(frame, name)


def get_labels(frame: pd.DataFrame) -> pd.Series:
    """Return integer labels from a validated data frame."""
    if "label" not in frame.columns:
        raise ValueError("The data frame must contain a label column.")
    labels = frame["label"].astype("int64")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1.")
    return labels

def load_sparse_feature_splits(data_dir: PathLike) -> Tuple[object, object, object]:
    """Load the saved TF-IDF and style sparse matrices."""
    folder = Path(data_dir) / "combined_features"
    return tuple(
        sparse.load_npz(folder / f"{name}.npz")
        for name in ("train", "validation", "test")
    )  # type: ignore[return-value]


def load_bert_embedding_splits(data_dir: PathLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved BERT embeddings in train, validation, and test order."""
    folder = Path(data_dir) / "bert_embeddings"
    embeddings = []
    for name in ("train", "validation", "test"):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as saved:
            embeddings.append(saved["embeddings"])
    return tuple(embeddings)  # type: ignore[return-value]
