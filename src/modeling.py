import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data_loader import load_review_split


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


def get_classification_scores(y_true, y_pred) -> dict:
    """Calculate the project's evaluation metrics for predicted labels."""
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "recall_negative": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall_positive": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def compare_masked_versus_unmasked_model(
    unmasked_model, masked_model, unmasked_dataset_path, masked_dataset_path,
    split_path, unmasked_threshold: float, masked_threshold: float,
) -> pd.DataFrame:
    """Compare fitted models on matching masked and unmasked test reviews."""
    X_test, y_test = load_review_split(unmasked_dataset_path, split_path, split="test")
    X_test_masked, y_test_masked = load_review_split(masked_dataset_path, split_path, split="test")
    if not X_test.index.equals(X_test_masked.index) or not y_test.equals(y_test_masked):
        raise ValueError("The masked and unmasked test reviews must match.")

    unmasked_predictions = (unmasked_model.decision_function(X_test) > unmasked_threshold).astype(int)
    masked_predictions = (masked_model.decision_function(X_test_masked) > masked_threshold).astype(int)

    results = {
        "Unmasked": get_classification_scores(y_test, unmasked_predictions),
        "Masked": get_classification_scores(y_test, masked_predictions),
    }

    print(f"Test reviews: {len(y_test):,}")
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("model")
