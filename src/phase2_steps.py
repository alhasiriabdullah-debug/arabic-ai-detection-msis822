"""Independent functions for the Phase 2 notebook workflow."""

from collections import Counter
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, Iterable, Tuple

import arabic_reshaper
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bidi.algorithm import get_display
from datasets import DatasetDict, load_dataset
from matplotlib import font_manager
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer
from wordcloud import WordCloud


def load_phase2_dataset(project_dir: Path) -> Dict[str, Any]:
    """Load the source dataset and create the initial text table."""
    dataset = load_dataset("KFUPM-JRCAI/arabic-generated-abstracts")
    summary = pd.DataFrame(
        [
            {"subset": name, "rows": len(subset), "columns": len(subset.column_names)}
            for name, subset in dataset.items()
        ]
    )
    frames = []
    for name, subset in dataset.items():
        frame = subset.to_pandas()
        frame["generation_method"] = name
        frames.append(frame)
    all_data = pd.concat(frames, ignore_index=True)
    human_keys = all_data["original_abstract"].str.strip()
    all_data["group_id"] = pd.factorize(human_keys, sort=True)[0]
    return {"dataset": dataset, "summary": summary, "all_data": all_data}


def prepare_text_table(all_data: pd.DataFrame, dataset: DatasetDict) -> pd.DataFrame:
    """Create one row per text and assign human or AI labels."""
    texts = all_data.melt(
        id_vars=["group_id", "generation_method"],
        value_vars=dataset["by_polishing"].column_names,
        var_name="text_source",
        value_name="text_raw",
    )
    texts["label"] = (texts["text_source"] != "original_abstract").astype(int)
    return texts


def check_data_quality(texts: pd.DataFrame) -> Dict[str, Any]:
    """Check missing values, duplicates, labels, and group consistency."""
    audit = texts.copy()
    is_text = audit["text_raw"].map(lambda value: isinstance(value, str))
    audit["text_key"] = (
        audit["text_raw"].where(is_text, pd.NA).astype("string").str.strip()
    )
    valid_texts = audit.loc[
        audit["text_key"].notna()
        & audit["text_key"].ne("").fillna(False)
        & audit["label"].isin([0, 1])
    ].copy()
    labels_per_text = valid_texts.groupby("text_key")["label"].nunique()
    groups_per_text = valid_texts.groupby("text_key")["group_id"].nunique()
    conflict_keys = labels_per_text[labels_per_text > 1].index
    cross_group_keys = groups_per_text[groups_per_text > 1].index
    quality_report = pd.Series(
        {
            "total_rows": len(audit),
            "missing_texts": audit["text_raw"].isna().sum(),
            "non_string_texts": (audit["text_raw"].notna() & ~is_text).sum(),
            "blank_texts": audit["text_key"].eq("").sum(),
            "invalid_labels": (~audit["label"].isin([0, 1])).sum(),
            "duplicate_entries_beyond_first": valid_texts.duplicated("text_key").sum(),
            "texts_with_conflicting_labels": len(conflict_keys),
            "texts_in_multiple_groups": len(cross_group_keys),
        }
    ).rename_axis("check").to_frame("count")
    return {
        "audit": audit,
        "valid_texts": valid_texts,
        "quality_report": quality_report,
        "conflict_keys": conflict_keys,
        "cross_group_keys": cross_group_keys,
    }


def quarantine_and_deduplicate(valid_texts: pd.DataFrame, conflict_keys: Iterable[str]) -> Dict[str, Any]:
    """Quarantine conflicting texts and remove repeated exact texts."""
    conflict_mask = valid_texts["text_key"].isin(conflict_keys)
    quarantined_texts = valid_texts.loc[conflict_mask].copy()
    retained_texts = valid_texts.loc[~conflict_mask].copy()
    duplicate_mask = retained_texts.duplicated("text_key", keep="first")
    removed_duplicates = retained_texts.loc[duplicate_mask].copy()
    clean_texts = retained_texts.loc[~duplicate_mask].copy().reset_index(drop=True)
    class_counts = clean_texts["label"].value_counts().sort_index().rename("text_count").to_frame()
    return {
        "quarantined_texts": quarantined_texts,
        "removed_duplicates": removed_duplicates,
        "clean_texts": clean_texts,
        "class_counts": class_counts,
    }


def link_related_groups(valid_texts: pd.DataFrame, clean_texts: pd.DataFrame) -> Dict[str, Any]:
    """Link groups that share the same trimmed text."""
    parent = {int(group_id): int(group_id) for group_id in valid_texts["group_id"].unique()}
    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item
    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first
    shared_rows = valid_texts[["text_key", "group_id"]].drop_duplicates()
    for _, group_rows in shared_rows.groupby("text_key"):
        groups = group_rows["group_id"].astype(int).tolist()
        for group_id in groups[1:]:
            union(groups[0], group_id)
    group_map = {group_id: find(group_id) for group_id in parent}
    linked = clean_texts.copy()
    linked["split_group_id"] = linked["group_id"].map(group_map)
    remaining_cross_groups = (
        linked.groupby("text_key")["split_group_id"].nunique().gt(1).sum()
    )
    return {
        "clean_texts": linked,
        "group_map": group_map,
        "remaining_cross_groups": int(remaining_cross_groups),
    }


def split_by_groups(clean_texts: pd.DataFrame, seed: int = 42) -> Dict[str, Any]:
    """Split linked groups into train, validation, and test sets."""
    group_ids = np.sort(clean_texts["split_group_id"].unique())
    rng = np.random.default_rng(seed)
    shuffled_groups = rng.permutation(group_ids)
    n_train = int(len(group_ids) * 0.70)
    n_validation = int(len(group_ids) * 0.15)
    train_groups = shuffled_groups[:n_train]
    validation_groups = shuffled_groups[n_train:n_train + n_validation]
    test_groups = shuffled_groups[n_train + n_validation:]
    split_map = {
        group_id: "train" for group_id in train_groups
    }
    split_map.update({group_id: "validation" for group_id in validation_groups})
    split_map.update({group_id: "test" for group_id in test_groups})
    split_data = clean_texts.copy()
    split_data["split"] = split_data["split_group_id"].map(split_map)
    train_df = split_data.loc[split_data["split"] == "train"].copy()
    validation_df = split_data.loc[split_data["split"] == "validation"].copy()
    test_df = split_data.loc[split_data["split"] == "test"].copy()
    split_summary = (
        split_data.groupby("split")
        .agg(
            texts=("text_raw", "size"),
            groups=("split_group_id", "nunique"),
            human=("label", lambda values: int((values == 0).sum())),
            ai_generated=("label", lambda values: int((values == 1).sum())),
        )
        .reset_index()
    )
    split_summary["text_percentage"] = (
        split_summary["texts"] / len(split_data) * 100
    ).round(2)
    return {
        "split_data": split_data,
        "train_df": train_df,
        "validation_df": validation_df,
        "test_df": test_df,
        "split_summary": split_summary,
    }


def normalize_arabic_text(split_data: pd.DataFrame) -> Dict[str, Any]:
    """Normalize Arabic letters, diacritics, and non-Arabic characters."""
    result = split_data.copy()
    diacritics_pattern = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
    non_arabic_pattern = re.compile(r"[^\u0621-\u063A\u0641-\u064A]+")
    letter_map = str.maketrans(
        {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي"}
    )
    def normalize(value: str) -> str:
        value = unicodedata.normalize("NFKC", value)
        value = diacritics_pattern.sub("", value)
        value = value.translate(letter_map)
        value = non_arabic_pattern.sub(" ", value)
        return re.sub(r"\s+", " ", value).strip()
    result["text_normalized"] = result["text_raw"].map(normalize)
    return {"split_data": result, "nonempty": result.loc[result["text_normalized"].ne("")].copy()}


def review_normalization(split_data: pd.DataFrame) -> Dict[str, Any]:
    """Find empty normalized texts and normalization collisions."""
    empty_mask = split_data["text_normalized"].eq("")
    labels_by_text = (
        split_data.loc[~empty_mask]
        .groupby("text_normalized")["label"]
        .nunique()
    )
    conflicting_keys = labels_by_text[labels_by_text > 1].index
    conflict_mask = split_data["text_normalized"].isin(conflicting_keys)
    excluded = split_data.loc[empty_mask | conflict_mask].copy()
    eligible = split_data.loc[~empty_mask & ~conflict_mask].copy()
    return {
        "empty_mask": empty_mask,
        "conflicting_normalized_keys": conflicting_keys,
        "normalized_conflict_rows": excluded,
        "normalized_eligible": eligible,
    }


def remove_stopwords_and_stem(normalized_eligible: pd.DataFrame) -> Dict[str, Any]:
    """Remove Arabic stopwords and create ISRI stemmed text."""
    arabic_stopwords = {
        re.sub(r"\s+", " ", word.strip()) for word in stopwords.words("arabic")
    }
    stemmer = ISRIStemmer()
    model_data = normalized_eligible.copy()
    model_data["text_no_stopwords"] = model_data["text_normalized"].map(
        lambda text: " ".join(word for word in text.split() if word not in arabic_stopwords)
    )
    model_data["text_stemmed"] = model_data["text_no_stopwords"].map(
        lambda text: " ".join(stemmer.stem(word) for word in text.split())
    )
    return {
        "model_data": model_data,
        "arabic_stopwords": arabic_stopwords,
        "stemmer": stemmer,
    }


def review_stem_collisions(model_data: pd.DataFrame) -> Dict[str, Any]:
    """Remove conflicting and repeated stemmed texts."""
    stem_labels = model_data.groupby("text_stemmed")["label"].nunique()
    conflict_keys = stem_labels[stem_labels > 1].index
    conflict_mask = model_data["text_stemmed"].isin(conflict_keys)
    stem_conflict_rows = model_data.loc[conflict_mask].copy()
    stem_candidates = model_data.loc[~conflict_mask].copy()
    repeat_mask = stem_candidates.duplicated("text_stemmed", keep="first")
    stem_repeat_rows = stem_candidates.loc[repeat_mask].copy()
    stem_ready = stem_candidates.loc[~repeat_mask].copy()
    return {
        "stem_conflict_keys": conflict_keys,
        "stem_conflict_rows": stem_conflict_rows,
        "stem_repeat_rows": stem_repeat_rows,
        "stem_ready": stem_ready,
    }


def build_eda_table(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Create text length and vocabulary features for EDA."""
    eda_train = train_df[["text_raw", "label"]].copy()
    arabic_stopword_set = set(stopwords.words("arabic"))
    word_pattern = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")
    eda_train["words"] = eda_train["text_raw"].map(word_pattern.findall)
    eda_train["word_count"] = eda_train["words"].map(len)
    eda_train["arabic_char_count"] = eda_train["text_raw"].map(
        lambda text: len("".join(word_pattern.findall(text)))
    )
    eda_train["sentence_count"] = eda_train["text_raw"].map(
        lambda text: max(1, len(re.findall(r"[.!؟?]+", text)))
    )
    eda_train["avg_words_per_sentence"] = (
        eda_train["word_count"] / eda_train["sentence_count"]
    )
    eda_train["type_token_ratio"] = eda_train["words"].map(
        lambda words: len(set(words)) / len(words) if words else 0
    )
    eda_train["stopword_rate"] = eda_train["words"].map(
        lambda words: (
            sum(word in arabic_stopword_set for word in words) / len(words)
            if words else 0
        )
    )
    eda_summary = eda_train.groupby("label")[
        ["word_count", "avg_words_per_sentence", "type_token_ratio", "stopword_rate"]
    ].agg(["mean", "median"]).round(2)
    return {"eda_train": eda_train, "eda_summary": eda_summary}


def compare_function_words(eda_train: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Count selected function words and punctuation marks."""
    function_words = ["التي", "الذي", "الي", "ان", "علي", "في", "كان", "من"]
    punctuation_marks = ["،", "؛", ".", ",", "؟", "?", "!", ":"]
    rows = []
    punctuation_rows = []
    for label, class_name in [(0, "Human"), (1, "AI-generated")]:
        frame = eda_train.loc[eda_train["label"] == label]
        words = [word for values in frame["words"] for word in values]
        total = max(len(words), 1)
        counts = Counter(words)
        for word in function_words:
            rows.append({"class": class_name, "item": word, "per_1000_words": round(counts[word] / total * 1000, 2)})
        punctuation = Counter("".join(frame["text_raw"]))
        for mark in punctuation_marks:
            punctuation_rows.append({"class": class_name, "item": mark, "per_1000_words": round(punctuation[mark] / total * 1000, 2)})
    return {
        "function_table": pd.DataFrame(rows),
        "punctuation_table": pd.DataFrame(punctuation_rows),
    }


def find_common_words(eda_train: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Find common content words and bigrams by class."""
    unigram_rows, bigram_rows = [], []
    for label, class_name in [(0, "Human"), (1, "AI-generated")]:
        words = [
            word for values in eda_train.loc[eda_train["label"] == label, "words"]
            for word in values
        ]
        counts = Counter(words)
        bigrams = Counter(zip(words, words[1:]))
        total = max(len(words), 1)
        for word, count in counts.most_common(12):
            unigram_rows.append(
                {"class": class_name, "word": word, "count": count, "per_1000_words": round(count / total * 1000, 2)}
            )
        for (first, second), count in bigrams.most_common(10):
            bigram_rows.append(
                {"class": class_name, "bigram": f"{first} {second}", "count": count, "per_1000_words": round(count / total * 1000, 2)}
            )
    return {"top_unigrams": pd.DataFrame(unigram_rows), "top_bigrams": pd.DataFrame(bigram_rows)}


def create_wordclouds(eda_train: pd.DataFrame, project_dir: Path) -> Dict[str, Path]:
    """Create and save one word cloud for each class."""
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, label, title, colors in [
        (axes[0], 0, "Human abstracts", "Blues"),
        (axes[1], 1, "AI-generated abstracts", "Oranges"),
    ]:
        counts = Counter(
            word
            for words in eda_train.loc[eda_train["label"] == label, "words"]
            for word in words
        )
        frequencies = {
            get_display(arabic_reshaper.reshape(word)): count
            for word, count in counts.most_common(120)
        }
        cloud = WordCloud(
            font_path=font_path,
            width=900,
            height=520,
            background_color="white",
            colormap=colors,
            max_words=120,
            random_state=42,
        ).generate_from_frequencies(frequencies)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    path = project_dir / "reports" / "figures" / "phase2_wordclouds.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"wordcloud_path": path}


def compare_text_lengths(eda_train: pd.DataFrame, project_dir: Path) -> Dict[str, Any]:
    """Create the training text length comparison figure."""
    human = eda_train.loc[eda_train["label"] == 0, "word_count"]
    ai = eda_train.loc[eda_train["label"] == 1, "word_count"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = range(0, 401, 10)
    ax.hist(human, bins=bins, weights=[100 / len(human)] * len(human), alpha=0.6, label="Human")
    ax.hist(ai, bins=bins, weights=[100 / len(ai)] * len(ai), alpha=0.6, label="AI-generated")
    ax.set(title="Word counts in training abstracts", xlabel="Arabic words per text", ylabel="Percentage of each class")
    ax.legend()
    fig.tight_layout()
    path = project_dir / "reports" / "figures" / "phase2_word_counts.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"length_figure_path": path, "texts_over_400": int((human > 400).sum() + (ai > 400).sum())}


def save_prepared_data(split_data: pd.DataFrame, stem_ready: pd.DataFrame, project_dir: Path) -> Dict[str, Any]:
    """Save clean and stemmed data for all three splits."""
    output_dir = project_dir / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for split_name in ("train", "validation", "test"):
        cleaned = split_data.loc[split_data["split"] == split_name].copy()
        stemmed = stem_ready.loc[stem_ready["split"] == split_name].copy()
        clean_path = output_dir / f"{split_name}_clean.parquet"
        stem_path = output_dir / f"{split_name}_stemmed.parquet"
        cleaned.to_parquet(clean_path, index=False)
        stemmed.to_parquet(stem_path, index=False)
        paths.extend([clean_path, stem_path])
    return {"output_dir": output_dir, "saved_paths": paths}
