import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE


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
    """Compare values of one pipeline parameter and return the best setting."""
    if len(parameters) != 1:
        raise ValueError("Exactly one parameter must be evaluated at a time.")

    parameter, values = next(iter(parameters.items()))
    best_score = -np.inf
    best_params = {}

    for value in values:
        candidate = clone(pipeline).set_params(**{parameter: value})
        results = evaluate_pipeline(candidate, X, y, cv, scoring)
        print(f"{parameter}: {value}")
        print(results.round(4))
        print()

        score = results.loc["f1_macro", "Validation mean"]
        if score > best_score:
            best_score = score
            best_params = {parameter: value}

    if not best_params:
        raise ValueError("No valid parameter result was found.")

    print(f"Best parameters: {best_params}")
    return best_params
