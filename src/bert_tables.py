"""Extract and resume the frozen Arabic BERT features for the three fixed splits."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from .bert_features import MAX_TOKENS, MODEL_ID, REVISION, encode_bert_texts, load_arabic_bert


WIDTH = 256
COLUMNS = [f"bert_{i:03d}" for i in range(WIDTH)]
CHUNK_ROWS = 256


def _atomic_write(path, write):
    """Publish only a complete file. NumPy keeps the suffix on the temporary path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _identity(texts, split, settings):
    info = dict(settings, split=split, rows=len(texts))
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode("utf-8"))
    # Include both raw text and row index, in order, without saving the abstracts.
    hashes = pd.util.hash_pandas_object(texts, index=True).to_numpy(dtype="<u8")
    digest.update(hashes.tobytes())
    info["signature"] = digest.hexdigest()
    return info["signature"], json.dumps(info, sort_keys=True)


def _checked(values, rows, source):
    if (values.shape != (rows, WIDTH) or values.dtype != np.float32
            or not np.isfinite(values).all()):
        raise ValueError(f"Invalid BERT values in {source}.")
    return values


def _read_finished(path, metadata, row_ids):
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if (saved["metadata"].item() == metadata
                    and np.array_equal(saved["row_index"], row_ids)):
                return _checked(saved["embeddings"], len(row_ids), path)
    return None


def build_bert_tables(train, validation, test, data_dir):
    """Return three indexed feature tables and save one .npz per split.

    Uses original text only, CPU inference, and the same pooling as the pilot.
    Rerunning after an interruption reuses the finished files and saved chunks
    that match the inputs. Each final archive holds embeddings, row_index and
    JSON metadata; embeddings are float32 and ordered bert_000 to bert_255.
    """
    folder = Path(data_dir) / "bert_embeddings"
    settings = dict(model=MODEL_ID, revision=REVISION, max_tokens=MAX_TOKENS,
                    pooling="last-hidden-content-mean-v1", width=WIDTH,
                    batch_size=4, torch=version("torch"), transformers=version("transformers"),
                    tokenizers=version("tokenizers"))
    encoder = None
    tables = []
    for split, frame in (("train", train), ("validation", validation), ("test", test)):
        if (frame.empty or not {"text_raw", "split"}.issubset(frame.columns)
                or not frame["split"].eq(split).fillna(False).all()):
            raise ValueError(f"Expected non-empty {split} rows with split and text_raw.")
        texts = frame["text_raw"]
        key, metadata = _identity(texts, split, settings)
        ids = texts.index.to_numpy()
        if ids.dtype.kind not in "iu":
            ids = texts.index.to_numpy(dtype=str)
        path = folder / f"{split}.npz"
        vectors = _read_finished(path, metadata, ids)
        if vectors is not None:
            print(f"{split}: {len(texts):,}/{len(texts):,} already complete.", flush=True)
        else:
            cache = folder / "checkpoints" / split / key
            ranges = [(lo, min(lo + CHUNK_ROWS, len(texts))) for lo in range(0, len(texts), CHUNK_ROWS)]
            chunks = [(lo, hi, cache / f"{lo}-{hi}.npy") for lo, hi in ranges]
            done = sum(hi - lo for lo, hi, part in chunks if part.is_file())
            print(f"{split}: {done:,}/{len(texts):,} already saved.", flush=True)
            vectors = np.empty((len(texts), WIDTH), dtype=np.float32)
            for lo, hi, part in chunks:
                if part.is_file():
                    block = _checked(np.load(part, allow_pickle=False), hi - lo, part)
                else:
                    if encoder is None:
                        print("Loading Arabic BERT Mini on CPU ...", flush=True)
                        encoder = load_arabic_bert()
                    started = perf_counter()
                    rows = texts.iloc[lo:hi]
                    encoded = encode_bert_texts(rows, *encoder, batch_size=settings["batch_size"])
                    if not encoded.index.equals(rows.index) or list(encoded.columns) != COLUMNS:
                        raise ValueError(f"{split}: the encoder changed the row or feature order.")
                    block = _checked(encoded.to_numpy(), hi - lo, split)
                    _atomic_write(part, lambda tmp: np.save(tmp, block, allow_pickle=False))
                    done += hi - lo
                    seconds = perf_counter() - started
                    print(f"{split}: {done:,}/{len(texts):,} saved ({seconds:.1f}s for this chunk).",
                          flush=True)
                vectors[lo:hi] = block
            _atomic_write(path, lambda tmp: np.savez(tmp, embeddings=vectors, row_index=ids,
                                                    metadata=metadata))
        tables.append(pd.DataFrame(vectors, index=texts.index, columns=COLUMNS))
    return tuple(tables)
