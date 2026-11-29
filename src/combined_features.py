"""Combine TF-IDF and the five Arabic writing-style features for each data split."""

from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import MaxAbsScaler


STYLE_COLUMNS = (
    "whitespace_ratio",
    "dislegomena_ratio",
    "punctuation_types_per_char",
    "sentence_count",
    "proper_noun_count",
)
SPLITS = ("train", "validation", "test")


def build_combined_features(tfidf_splits, style_splits, vectorizer, data_dir):
    """Return three CSR matrices and save them in data_dir/combined_features.

    Pass both collections in train, validation, test order. The TF-IDF rows
    must already match the corresponding style table's row order. The first
    columns keep the fitted vectorizer's order; the last five follow STYLE_COLUMNS.
    """
    if len(tfidf_splits) != len(SPLITS) or len(style_splits) != len(SPLITS):
        raise ValueError("Provide train, validation, and test in both collections.")

    text_width = len(vectorizer.vocabulary_)
    scaler = MaxAbsScaler()
    matrices = []
    for name, text, style in zip(SPLITS, tfidf_splits, style_splits):
        if not sparse.issparse(text) or text.shape != (len(style), text_width):
            raise ValueError(f"{name}: check the sparse TF-IDF matrix dimensions.")
        if not style.columns.is_unique or set(style.columns) != set(STYLE_COLUMNS):
            raise ValueError(f"{name}: expected exactly the five writing-style columns.")

        values = style.loc[:, list(STYLE_COLUMNS)].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name}: style features must be finite and non-negative.")
        if name == "train":
            scaler.fit(values)
        scaled_style = sparse.csr_matrix(scaler.transform(values))
        matrices.append(sparse.hstack((text, scaled_style), format="csr", dtype=np.float32))

    folder = Path(data_dir) / "combined_features"
    folder.mkdir(parents=True, exist_ok=True)
    for name, matrix, style in zip(SPLITS, matrices, style_splits):
        sparse.save_npz(folder / f"{name}.npz", matrix)
        style.index.to_frame(index=False, name="row_index").to_csv(
            folder / f"{name}_rows.csv", index=False
        )
    joblib.dump(
        {"vectorizer": vectorizer, "style_scaler": scaler, "style_columns": STYLE_COLUMNS},
        folder / "transformers.joblib",
    )
    return tuple(matrices)
