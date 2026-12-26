import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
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
