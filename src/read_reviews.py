import gzip
import json
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "goodreads_reviews_spoiler_raw.json.gz"
CONTROL_WHITESPACE = str.maketrans("", "", "\n\r\t")


def review_character_length(text: str) -> int:
    """Count characters excluding newlines, carriage returns and tabs."""
    return len(text.translate(CONTROL_WHITESPACE))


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
