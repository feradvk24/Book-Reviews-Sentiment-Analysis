import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE


def get_scoring() -> dict:
    return {
        "f1_macro": "f1_macro",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "balanced_accuracy": "balanced_accuracy",
        "recall_negative": make_scorer(recall_score, pos_label=0, zero_division=0),
        "recall_positive": "recall",
    }


def create_pipeline(
    classifier,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 5,
    stop_words: list[str] | None = None,
    use_tfidf: bool = True,
) -> Pipeline:
    """Create a text classification pipeline for the supplied classifier."""
    classifier = clone(classifier)
    if classifier.get_params(deep=False).get("random_state", RANDOM_STATE) is None:
        classifier.set_params(random_state=RANDOM_STATE)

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


def evaluate_parameter(pipeline: Pipeline, X, y, cv, scoring: dict, parameters: dict) -> dict:
    """Compare pipeline parameter configurations and return the best setting."""
    best_score = -np.inf
    best_params = {}

    for params in ParameterGrid(parameters):
        candidate = clone(pipeline).set_params(**params)
        results = evaluate_pipeline(candidate, X, y, cv, scoring)
        print(f"Parameters: {params}")
        print(results.round(4))
        print()

        score = results.loc["f1_macro", "Validation mean"]
        if score > best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise ValueError("No valid parameter result was found.")

    print(f"Best parameters: {best_params}")
    return best_params
