"""Build the five stylometric features, saving expensive Arabic POS counts in batches."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .feature_engineering import (
    build_stylometric_features,
    count_proper_nouns,
    load_arabic_pos_model,
)


def _model_id(nlp):
    """Identify the installed Stanza release and the Arabic processor packages."""
    if nlp.lang != "ar":
        raise ValueError("Feature 44 needs the Arabic POS pipeline.")
    packages = [(name, [spec.package for spec in specs]) for name, specs in nlp.load_list]
    return json.dumps(["PROPN-v1", version("stanza"), nlp.lang, packages])


def _checkpoint_path(folder, split, raw_texts, model_id):
    """Changing the text, its order, or the tagger gives a different checkpoint."""
    signature = hashlib.sha256(model_id.encode("utf-8"))
    for text in raw_texts.fillna("").astype(str):
        encoded = text.encode("utf-8")
        signature.update(len(encoded).to_bytes(8, "big"))
        signature.update(encoded)
    return folder / f"{split}-{signature.hexdigest()}.json"


def _checked_counts(values, total):
    if (not isinstance(values, list) or len(values) > total
            or any(type(v) is not int or v < 0 for v in values)):
        raise ValueError("Invalid proper noun counts; expected non-negative integers.")
    return values


def _save_counts(path, counts):
    # Replace only after the complete new prefix has been written and closed.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(counts, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def _count_split(frame, nlp, folder, split, model_id, seed, checkpoint_rows):
    total = len(frame)
    path = _checkpoint_path(folder, split, frame["text_raw"], model_id)
    counts = []
    if path.is_file():
        counts = _checked_counts(json.loads(path.read_text(encoding="utf-8")), total)
    elif seed is not None:
        # A seed is the untouched Series from the head of this split, tagged with nlp.
        if (not isinstance(seed, pd.Series) or seed.name != "proper_noun_count"
                or not seed.index.equals(frame.index[:len(seed)])):
            raise ValueError("Pass the proper noun counts from the first training rows in order.")
        counts = _checked_counts(seed.tolist(), total)
        _save_counts(path, counts)

    print(f"{split}: {len(counts):,}/{total:,} already saved.", flush=True)
    for start in range(len(counts), total, checkpoint_rows):
        batch = frame.iloc[start:start + checkpoint_rows]
        values = count_proper_nouns(batch, nlp, batch_size=16)
        if not values.index.equals(batch.index):
            raise RuntimeError("POS results are not aligned with the input rows.")
        counts.extend(values.tolist())
        _save_counts(path, counts)
        print(f"\r{split}: {len(counts):,}/{total:,} saved", end="", flush=True)
    print()
    return pd.Series(counts, index=frame.index, name="proper_noun_count", dtype="int64")


def build_style_tables(train, validation, test, data_dir, *, nlp=None,
                       train_seed=None, checkpoint_rows=100):
    """Return five feature columns per split and save them to data_dir/stylometry.

    Call again after an interruption to resume. Optionally reuse the exact Series
    from count_proper_nouns(train.head(n), nlp) from the current notebook session.
    Both nlp and train_seed may be omitted on a fresh run. The saved CSV index
    (row_index) identifies the row in its split; it is not a model feature.
    """
    if not isinstance(checkpoint_rows, int) or checkpoint_rows < 1:
        raise ValueError("checkpoint_rows must be a positive integer.")
    output = Path(data_dir) / "stylometry"
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if nlp is None:
        nlp = load_arabic_pos_model()
    model_id = _model_id(nlp)
    tables = build_stylometric_features(train, validation, test)

    for split, frame, table in zip(("train", "validation", "test"),
                                   (train, validation, test), tables):
        seed = train_seed if split == "train" else None
        table["proper_noun_count"] = _count_split(
            frame, nlp, checkpoints, split, model_id, seed, checkpoint_rows
        )
        path = output / f"{split}.csv"
        temporary = path.with_suffix(".csv.tmp")
        table.to_csv(temporary, index_label="row_index")
        temporary.replace(path)
    return tables
