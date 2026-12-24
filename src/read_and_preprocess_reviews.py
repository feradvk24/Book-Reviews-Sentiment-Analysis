import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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

    with TemporaryDirectory(dir=output_path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / output_path.name
        with (
            gzip.open(full_reviews_dataset, "rt", encoding="utf-8") as reviews_file,
            gzip.open(temporary_path, "wt", encoding="utf-8") as output_file,
        ):
            for line in reviews_file:
                if json.loads(line)["book_id"] in book_ids:
                    output_file.write(line)

        output_path.hardlink_to(temporary_path)

    return output_path
