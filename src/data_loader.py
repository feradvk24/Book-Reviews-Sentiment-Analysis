from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def load_review_split(
    dataset_path: str | Path,
    split_path: str | Path,
    split: str = "train",
    use_tokens: bool = True,
) -> tuple[pd.Series, pd.Series]:
    """Load a saved partition as review strings and binary sentiment labels."""
    assignments = pd.read_parquet(split_path)
    review_ids = assignments.loc[assignments["split"] == split, "review_id"]
    if review_ids.empty or not review_ids.is_unique:
        raise ValueError(f"Invalid or empty split: {split}")

    text_column = "tokens" if use_tokens else "review_text"
    reviews = pd.read_parquet(
        dataset_path,
        columns=["review_id", "rating", text_column],
        filters=[("review_id", "in", review_ids.tolist())],
    ).set_index("review_id")
    if not reviews.index.is_unique or set(reviews.index) != set(review_ids):
        raise ValueError("The dataset does not match the saved split.")

    reviews = reviews.loc[review_ids]
    X = reviews[text_column].map(" ".join) if use_tokens else reviews[text_column]
    y = (reviews["rating"] >= 4).astype(int)
    return X, y


def create_bag_of_words(
    reviews: pd.Series,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 5,
    stop_words: list[str] | None = None,
    verbose: bool = True,
):
    """Fit a count vectorizer on training reviews and report matrix statistics."""
    vectorizer = CountVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words=stop_words,
        dtype=np.int32,
    )
    matrix = vectorizer.fit_transform(reviews)
    if verbose:
        rows, columns = matrix.shape
        sparsity = 1 - matrix.nnz / (rows * columns)
        memory = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes

        print(f"N-gram range: {ngram_range}")
        print(f"Matrix shape: {rows:,} x {columns:,}")
        print(f"Vocabulary size: {columns:,}")
        print(f"Nonzero entries: {matrix.nnz:,}")
        print(f"Sparsity: {sparsity:.4%}")
        print(f"Sparse matrix memory: {memory / 1024**2:.2f} MiB")
    return vectorizer, matrix
