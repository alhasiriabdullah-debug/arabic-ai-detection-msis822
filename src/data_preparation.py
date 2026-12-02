"""Data loading and validation functions for the Arabic text project."""

from pathlib import Path
from typing import Iterable, Tuple, Union

import pandas as pd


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
