# Arabic AI Text Detection - MSIS822

This project classifies Arabic abstracts as human-written or AI-generated.

## Repository Structure

```text
arabic-ai-detection-msis822/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
│   ├── data_preparation.py
│   ├── modeling.py
│   ├── visualization.py
│   ├── utils.py
│   ├── feature_engineering.py
│   ├── style_tables.py
│   ├── bert_features.py
│   ├── bert_tables.py
│   └── evaluation.py
├── models/
├── reports/
│   ├── figures/
│   └── presentations/
├── docs/
├── requirements.txt
├── environment.yml
└── .gitignore
```

The large raw and processed data files and trained model files stay local and are excluded by `.gitignore`. The code, notebooks, documentation, and small report files are version controlled.

## Phase 1: Project Setup and Data Acquisition

I created the GitHub repository, downloaded the dataset, checked its structure, and counted the texts in each class.

## Dataset

Source: [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)

| Subset | Source rows |
| --- | ---: |
| by_polishing | 2,851 |
| from_title | 2,963 |
| from_title_and_content | 2,574 |
| Total | 8,388 |

Each source row has one human-written abstract and four AI-generated versions. The five text columns are:

- `original_abstract`
- `allam_generated_abstract`
- `jais_generated_abstract`
- `llama_generated_abstract`
- `openai_generated_abstract`

All five columns have the `string` data type in the three subsets.

## Initial Data Checks

I found no missing texts, blank texts, or fully duplicated rows within each subset.

After combining the subsets and removing spaces from the start and end of the human abstracts, I found 2,992 different human abstracts. The other 5,396 human entries repeat an abstract. Repeated human abstracts can still have different AI-generated versions.

## Class Distribution Before Cleaning

| Class | Label | Text entries | Percentage |
| --- | ---: | ---: | ---: |
| Human | 0 | 8,388 | 20% |
| AI-generated | 1 | 33,552 | 80% |
| Total | | 41,940 | 100% |

These numbers include repeated texts. I also added a `group_id` to link texts related to the same human abstract.

## Phase 2: Data Preparation and Exploration

I checked the texts for duplicates and conflicting labels. I split the data into training, validation, and test sets. Related texts stay in the same set, and I checked for text overlap between the sets.

I cleaned the Arabic text, removed Arabic stopwords, and made a stemmed version using ISRIStemmer. I kept the original text for checks that use punctuation.

| Set | Clean texts | Stemmed texts |
| --- | ---: | ---: |
| Training | 25,596 | 25,566 |
| Validation | 5,432 | 5,430 |
| Test | 5,481 | 5,473 |

The stemmed version has fewer texts because some texts became the same or had conflicting labels after processing.

I used the training data to compare text lengths, common words, two-word phrases, function words, and punctuation. I also created an Arabic word cloud for each class and a chart of word counts. Five training texts are longer than the 400-word range shown in the word-count chart.

The processed data is saved locally in `data/processed/`. The figures are in `reports/figures/`.

## Phase 3: Feature Engineering

I kept the same training, validation, and test sets from Phase 2. I used the normalized text to build TF-IDF features for single words and pairs of words. I fitted TF-IDF on the training set and used the same vocabulary for validation and test.

I also measured five features of writing style:

| Feature | What I counted |
| --- | --- |
| Whitespace ratio | Whitespace characters divided by all characters in the original text |
| Words used twice | Distinct words used exactly twice divided by all distinct words in the normalized text |
| Punctuation types per character | Different punctuation marks divided by all characters in the original text |
| Sentence count | Sentences based on punctuation and line breaks |
| Proper noun count | Words tagged as proper nouns by Stanza in the original Arabic text |

The style rows matched the text rows in each set, and the five columns had no missing values. I scaled these columns using the maximum absolute values from training. I added them to the 20,000 TF-IDF columns.

TF-IDF measures the importance of words and word pairs, and the five style features describe how an abstract is written. I also wanted features that use the surrounding words, so I used [Arabic BERT Mini](https://huggingface.co/asafaya/bert-mini-arabic/tree/aa66a0dafdb30f08882b4f0603a81c74af3d7ba1). The mini model runs on my CPU. I used it as a separate feature set and kept its weights fixed.

I gave BERT the original Arabic text. The input limit was 256 tokens per abstract, including the special tokens. For longer abstracts I used the first part that fit. I averaged the last-layer vectors for the text tokens, leaving out padding and special tokens. This gave me 256 numbers per abstract.

| Set | Texts | TF-IDF + style features per text | BERT features per text |
| --- | ---: | ---: | ---: |
| Training | 25,566 | 20,005 | 256 |
| Validation | 5,430 | 20,005 | 256 |
| Test | 5,473 | 20,005 | 256 |

The style tables are saved locally in `data/processed/stylometry/`. The combined sparse matrices, row indices, fitted vectorizer, and scaler are in `data/processed/combined_features/`.

The BERT files are `train.npz`, `validation.npz`, and `test.npz` in `data/processed/bert_embeddings/`. Each file includes the vectors, their row indices, and the model settings. The code saves progress every 256 texts so it can resume after an interruption.

## Running the Notebooks

I used Python 3.8.20. The packages are listed in [requirements.txt](../requirements.txt), and the Conda environment is in [environment.yml](../environment.yml).

From the project folder, run:

1. `conda env create -f environment.yml`
2. `conda activate msis822`
3. `jupyter notebook`

Run [notebooks/data_acquisition.ipynb](../notebooks/data_acquisition.ipynb) for Phase 1, then [notebooks/data_preprocessing_eda.ipynb](../notebooks/data_preprocessing_eda.ipynb) for Phase 2. The dataset is loaded from Hugging Face. The Phase 2 notebook also needs the NLTK stopwords data, which I downloaded when running it.

For Phase 3, download the Arabic Stanza resources once in the `msis822` environment:

```bash
python -c "import stanza; stanza.download('ar', processors='tokenize,mwt,pos')"
```

Open the [Phase 3 notebook](../notebooks/feature_engineering.ipynb) in the `notebooks/` folder after running Phase 2. The functions for TF-IDF and writing style are in [feature_engineering.py](../src/feature_engineering.py), [style_tables.py](../src/style_tables.py), and [combined_features.py](../src/combined_features.py). The BERT encoder is in [bert_features.py](../src/bert_features.py), and [bert_tables.py](../src/bert_tables.py) saves the vectors for each split. The first BERT run downloads the model and tokenizer.

## Phase 4: Model Building and Evaluation

I trained three traditional classifiers using the TF-IDF and style features: Logistic Regression, Linear SVM, and Naive Bayes. I used the validation set to compare the models and kept the test set for the final evaluation.

| Model | Validation F1 | Validation ROC-AUC |
| --- | ---: | ---: |
| Linear SVM | 0.9920 | 0.9977 |
| Logistic Regression | 0.9869 | 0.9969 |
| Naive Bayes | 0.9741 | 0.9909 |

Linear SVM was the best model on the validation set. On the held-out test set, it achieved 98.65% accuracy, 99.72% precision, 98.81% recall, 99.26% F1, and 99.70% ROC-AUC.

I also tested the 256-dimensional Arabic BERT embeddings with Linear SVM and Logistic Regression. The BERT Linear SVM achieved 98.49% F1 and 99.50% ROC-AUC on the test set. In this experiment, the TF-IDF and style feature set performed better than BERT embeddings alone.

The confusion matrices and ROC curve are saved under `reports/figures/`. The metric tables are saved under `reports/metrics/`. The test set was used only after selecting the model using validation results.

## Current Progress

Phase 3 feature extraction and the main Phase 4 model comparison are complete. The next step is to review the final figures, save the notebook, and push the final Phase 4 progress to GitHub.
