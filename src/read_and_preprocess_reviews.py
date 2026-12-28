import gzip
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
from nltk.tokenize import TweetTokenizer

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "goodreads_reviews_spoiler_raw.json.gz"
CONTROL_WHITESPACE = str.maketrans("", "", "\n\r\t")
RATING_SCORE = r"(?:[1-5](?:\.\d+)?|one|two|three|four|five)"
RATING_PATTERN = re.compile(
    rf"\b{RATING_SCORE}[\s-]*stars?\b|\b{RATING_SCORE}\s*(?:/|out of)\s*(?:5|five)\b(?:[\s-]*stars?\b)?",
    re.IGNORECASE,
)
STANDALONE_DECIMAL_PATTERN = re.compile(r"(?<![\w.])(?:[1-4]\.\d+|5\.0+)(?!\w|\.\d)")


def review_character_length(text: str) -> int:
    """Count characters excluding newlines, carriage returns and tabs."""
    return len(text.translate(CONTROL_WHITESPACE))


def count_ngrams(words: list[str], ngram_size: int) -> Counter:
    """Count consecutive sequences of words of the specified length."""
    if ngram_size < 1:
        raise ValueError("ngram_size must be positive.")

    counts = Counter()
    for i in range(len(words) - ngram_size + 1):
        counts[" ".join(words[i:i + ngram_size])] += 1

    return counts


def preprocess_review(
    review: dict,
    tokenizer: TweetTokenizer,
    remove_spoiler_tags: bool = False,
    remove_urls: bool = False,
    mask_rating_mentions: bool = False,
    mask_standalone_decimals: bool = False,
) -> dict:
    """Normalize review whitespace and add the number of word tokens."""
    text = review.get("review_text") or ""
    if remove_spoiler_tags:
        text = text.replace("(view spoiler)", " ").replace("(hide spoiler)", " ")
        text = text.replace("[", " ").replace("]", " ")
    if remove_urls:
        text = re.sub(r"\b(?:https?://|www\.)\S+", " ", text, flags=re.IGNORECASE)
    if mask_rating_mentions:
        text = RATING_PATTERN.sub("RATING_MENTION", text)
    if mask_standalone_decimals:
        text = STANDALONE_DECIMAL_PATTERN.sub("RATING_MENTION", text)

    text = " ".join(text.split())
    tokens = tokenizer.tokenize(text)
    words = [token for token in tokens if any(char.isalnum() for char in token)]
    return {**review, "review_text": text, "tokens": words, "word_count": len(words)}


def read_reviews(
    shorter_than: int | None = None,
    longer_than: int | None = None,
    stop_at: int | None = None,
) -> list[dict]:
    """Return reviews within exclusive character-length bounds, optionally limiting matches."""
    if stop_at is not None and stop_at < 0:
        raise ValueError("stop_at must be nonnegative.")
    if stop_at == 0:
        return []

    matches = []
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as reviews_file:
        for line in reviews_file:
            review = json.loads(line)
            length = review_character_length(review.get("review_text") or "")
            if shorter_than is not None and length >= shorter_than:
                continue
            if longer_than is not None and length <= longer_than:
                continue

            matches.append(review)
            if stop_at is not None and len(matches) >= stop_at:
                break

    return matches


def filter_reviews_by_genre(
    full_reviews_dataset: str | Path,
    genre_dataset: str | Path,
    output_path: str | Path,
) -> Path:
    """Save English reviews matching the genre's book IDs and return the output path."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output file already exists: {output_path}")

    with gzip.open(genre_dataset, "rt", encoding="utf-8") as genre_file:
        book_ids = {json.loads(line)["book_id"] for line in genre_file}

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=output_path.parent, delete_on_close=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
        temporary_file.close()
        with (
            gzip.open(full_reviews_dataset, "rt", encoding="utf-8") as reviews_file,
            gzip.open(temporary_path, "wt", encoding="utf-8") as output_file,
        ):
            for line in reviews_file:
                if json.loads(line)["book_id"] in book_ids:
                    output_file.write(line)

        output_path.hardlink_to(temporary_path)

    return output_path


def preprocess_dataset(
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 10_000,
    drop_review_scores: list[int] | None = None,
    minimum_words: int = 0,
    remove_spoiler_tags: bool = False,
    remove_urls: bool = False,
    mask_rating_mentions: bool = False,
    mask_standalone_decimals: bool = False,
) -> Path:
    """Clean and tokenize reviews in batches, filtering by rating and word count."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output file already exists: {output_path}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if minimum_words < 0:
        raise ValueError("minimum_words must be nonnegative.")

    schema = pa.schema([
        ("review_id", pa.string()),
        ("book_id", pa.string()),
        ("rating", pa.int8()),
        ("review_text", pa.string()),
        ("tokens", pa.list_(pa.string())),
        ("word_count", pa.int32()),
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = TweetTokenizer()
    scores_to_drop = set(drop_review_scores or [])
    batch = []

    with NamedTemporaryFile(dir=output_path.parent, delete_on_close=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
        temporary_file.close()
        with (
            gzip.open(input_path, "rt", encoding="utf-8") as reviews_file,
            pq.ParquetWriter(temporary_path, schema) as writer,
        ):
            for line in reviews_file:
                review = json.loads(line)
                rating = review.get("rating")
                if rating not in (0, 1, 2, 3, 4, 5) or rating in scores_to_drop:
                    continue

                text = review.get("review_text")
                if not isinstance(text, str) or not text.strip():
                    continue

                review = preprocess_review(review, tokenizer, remove_spoiler_tags, remove_urls)
                if not review["review_text"] or review["word_count"] < minimum_words:
                    continue

                text = review["review_text"]
                has_rating = mask_rating_mentions and RATING_PATTERN.search(text)
                has_decimal = mask_standalone_decimals and STANDALONE_DECIMAL_PATTERN.search(text)
                if has_rating or has_decimal:
                    review = preprocess_review(
                        review, tokenizer,
                        mask_rating_mentions=mask_rating_mentions,
                        mask_standalone_decimals=mask_standalone_decimals,
                    )

                batch.append(review)
                if len(batch) == batch_size:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()

            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))

        output_path.hardlink_to(temporary_path)

    return output_path
