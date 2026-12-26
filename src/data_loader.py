from pathlib import Path

import pandas as pd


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
