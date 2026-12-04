"""Common notebook setup for the MSIS822 project.

The notebooks run this file once with:
    %run ../src/notebook_setup.py
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import Image
from IPython.utils.io import capture_output
from scipy import sparse

project_dir = Path.cwd().resolve()
if project_dir.name == "notebooks":
    project_dir = project_dir.parent

if not (project_dir / "requirements.txt").is_file():
    raise RuntimeError("Open Jupyter from the project folder or its notebooks folder.")

data_dir = project_dir / "data" / "processed"
metrics_dir = project_dir / "reports" / "metrics"
figures_dir = project_dir / "reports" / "figures"

if str(project_dir) not in sys.path:
    sys.path.insert(0, str(project_dir))

from src.data_preparation import (
    run_phase2_pipeline,
    get_labels,
    load_bert_embedding_splits,
    load_processed_splits,
    load_sparse_feature_splits,
    validate_splits,
)
from src.feature_engineering import (
    build_stylometric_features,
    build_tfidf_features,
    count_proper_nouns,
    load_arabic_pos_model,
)
from src.style_tables import build_style_tables
from src.combined_features import build_combined_features
from src.bert_features import encode_bert_texts, load_arabic_bert, run_bert_pilot
from src.bert_tables import build_bert_tables
from src.modeling import (
    build_candidate_models,
    evaluate_models,
    evaluate_selected_model,
    select_best_model,
    train_and_evaluate,
    train_bert_and_evaluate,
)
from src.evaluation import (
    combine_metric_tables,
    save_confusion_matrix,
    save_roc_curves,
    save_feature_importance_chart,
)

print("Notebook setup loaded")
print("Project folder:", project_dir)

from src.phase2_steps import (
    load_phase2_dataset,
    prepare_text_table,
    check_data_quality,
    quarantine_and_deduplicate,
    link_related_groups,
    split_by_groups,
    normalize_arabic_text,
    review_normalization,
    remove_stopwords_and_stem,
    review_stem_collisions,
    build_eda_table,
    compare_function_words,
    find_common_words,
    create_wordclouds,
    compare_text_lengths,
    save_prepared_data,
)
