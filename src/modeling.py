import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


def create_pipeline(
    classifier,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 5,
    stop_words: list[str] | None = None,
    use_tfidf: bool = True,
) -> Pipeline:
    """Create a text classification pipeline for the supplied classifier."""
    return Pipeline([
        ("bow", CountVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            ngram_range=ngram_range,
            min_df=min_df,
            stop_words=stop_words,
            dtype=np.int32,
        )),
        ("tfidf", TfidfTransformer() if use_tfidf else "passthrough"),
        ("classifier", classifier),
    ])


def evaluate_pipeline(pipeline: Pipeline, X, y, cv, scoring: dict) -> pd.DataFrame:
    """Evaluate a pipeline with cross-validation and summarize its scores."""
    scores = cross_validate(
        pipeline, X, y, cv=cv, scoring=scoring, return_train_score=True
    )
    return pd.DataFrame({
        "Training mean": [scores[f"train_{metric}"].mean() for metric in scoring],
        "Validation mean": [scores[f"test_{metric}"].mean() for metric in scoring],
        "Validation std": [scores[f"test_{metric}"].std() for metric in scoring],
    }, index=scoring.keys())
