"""Feature extraction for the MSIS822 Arabic text classification project."""

import numpy as np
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
