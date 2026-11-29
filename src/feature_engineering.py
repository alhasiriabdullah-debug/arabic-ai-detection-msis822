"""Feature extraction for the MSIS822 Arabic text classification project."""

from collections import Counter
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(train, validation, test):
    """Fit TF-IDF on training text and transform the other splits."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train = vectorizer.fit_transform(train["text_normalized"].fillna(""))
    X_validation = vectorizer.transform(validation["text_normalized"].fillna(""))
    X_test = vectorizer.transform(test["text_normalized"].fillna(""))

    return vectorizer, X_train, X_validation, X_test


def build_stylometric_features(train, validation, test):
    """Extract the assigned features 4, 14, 24, and 34 from each split.

    Feature 14 counts word types that occur exactly twice, divided by the
    number of distinct word types. Sentence counts are based on punctuation
    and newlines, as in the Phase 2 EDA.
    """
    def extract(frame):
        required = {"text_raw", "text_normalized"}
        if not required.issubset(frame.columns):
            raise ValueError("The input needs text_raw and text_normalized columns")

        rows = []
        for raw, normalized in zip(frame["text_raw"], frame["text_normalized"]):
            raw = raw if isinstance(raw, str) else ""
            normalized = normalized if isinstance(normalized, str) else ""
            characters = len(raw)
            words = normalized.split()
            word_counts = Counter(words)
            punctuation_types = {
                char for char in raw if unicodedata.category(char).startswith("P")
            }
            sentences = re.split(r"[.!?؟؛\n]+", raw)

            rows.append({
                "whitespace_ratio": sum(c.isspace() for c in raw) / characters if characters else 0.0,
                "dislegomena_ratio": (
                    sum(count == 2 for count in word_counts.values()) / len(word_counts)
                    if word_counts else 0.0
                ),
                "punctuation_types_per_char": len(punctuation_types) / characters if characters else 0.0,
                "sentence_count": max(1, sum(bool(s.strip()) for s in sentences)) if raw.strip() else 0,
            })

        return pd.DataFrame.from_records(rows, index=frame.index, columns=[
            "whitespace_ratio",
            "dislegomena_ratio",
            "punctuation_types_per_char",
            "sentence_count",
        ])

    return extract(train), extract(validation), extract(test)


def load_arabic_pos_model():
    """Load Stanza's Arabic tokenizer and POS tagger on CPU.

    Install stanza and its Arabic tokenize/mwt/pos resources before calling.
    """
    import stanza

    return stanza.Pipeline(
        lang="ar",
        processors="tokenize,mwt,pos",
        use_gpu=False,
        download_method=None,
    )


def count_proper_nouns(frame, nlp, batch_size=16):
    """Count Arabic words with the UPOS tag PROPN in each original text."""
    import stanza

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if "text_raw" not in frame.columns:
        raise ValueError("The input needs a text_raw column")

    values = frame["text_raw"].fillna("").astype(str).tolist()
    counts = []
    for start in range(0, len(values), batch_size):
        documents = [
            stanza.Document([], text=text)
            for text in values[start:start + batch_size]
        ]
        tagged = nlp(documents)
        if len(tagged) != len(documents):
            raise RuntimeError("The POS tagger returned a different document count")
        counts.extend(
            sum(word.upos == "PROPN" for sent in doc.sentences for word in sent.words)
            for doc in tagged
        )

    return pd.Series(counts, index=frame.index, name="proper_noun_count", dtype="int64")
