"""Extract features from original Arabic abstracts with a frozen Arabic BERT Mini."""

from time import perf_counter

import numpy as np
import pandas as pd


# Model: https://huggingface.co/asafaya/bert-mini-arabic (Safaya et al., 2020).
MODEL_ID = "asafaya/bert-mini-arabic"
REVISION = "aa66a0dafdb30f08882b4f0603a81c74af3d7ba1"
MAX_TOKENS = 256  # Includes [CLS] and [SEP]; longer texts are truncated.


def load_arabic_bert():
    """Load the tokenizer and pretrained encoder on CPU. The first call downloads them."""
    from transformers import AutoTokenizer, BertModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True)
    model = BertModel.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=True, add_pooling_layer=False
    )
    return tokenizer, model.cpu().eval()


def encode_bert_texts(texts, tokenizer, model, batch_size=4):
    """One float32 row per original text, in input order. Use a CPU encoder."""
    import torch

    if batch_size < 1 or texts.empty:
        raise ValueError("Provide at least one text and a positive batch size.")
    if not texts.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Use non-empty original strings from text_raw.")

    width = model.config.hidden_size
    vectors = np.empty((len(texts), width), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts.iloc[start:start + batch_size].tolist()
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_TOKENS,
                return_special_tokens_mask=True, return_tensors="pt",
            )
            special = inputs.pop("special_tokens_mask")
            keep = inputs["attention_mask"].numpy().astype(bool) & ~special.numpy().astype(bool)
            counts = keep.sum(axis=1, keepdims=True).astype(np.float32)
            if (counts == 0).any():
                raise ValueError("A text has no content tokens after tokenization.")
            hidden = model(**inputs).last_hidden_state.cpu().numpy()
            # Average content tokens only; exclude padding, [CLS], and [SEP].
            vectors[start:start + len(batch)] = (hidden * keep[:, :, None]).sum(axis=1) / counts

    if not np.isfinite(vectors).all():
        raise ValueError("The encoder returned a non-finite embedding.")
    columns = [f"bert_{i:03d}" for i in range(width)]
    return pd.DataFrame(vectors, index=texts.index, columns=columns)


def run_bert_pilot(train):
    """Time a repeatable five-text trial using only the training split."""
    if not {"split", "text_raw"}.issubset(train.columns) or len(train) < 5:
        raise ValueError("Pass the training frame with split, text_raw, and at least five rows.")
    if not train["split"].eq("train").fillna(False).all():
        raise ValueError("The pilot expects training rows only.")
    texts = train["text_raw"].sample(n=5, random_state=42)

    print("Loading Arabic BERT Mini on CPU ...", flush=True)
    start = perf_counter()
    tokenizer, model = load_arabic_bert()
    print(f"Model setup: {perf_counter() - start:.2f} seconds", flush=True)
    start = perf_counter()
    embeddings = encode_bert_texts(texts, tokenizer, model)
    print("BERT shape:", embeddings.shape)
    print(f"Encoding time for 5 texts: {perf_counter() - start:.2f} seconds")
    return embeddings
