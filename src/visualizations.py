from collections import Counter

import matplotlib.pyplot as plt
from wordcloud import WordCloud

from src.config import RANDOM_STATE


def plot_word_frequencies(word_counts: Counter, review_count: int, unit: str = "tokens") -> None:
    print(f"Reviews: {review_count:,}")
    print(f"Total {unit}: {word_counts.total():,}")
    print(f"Vocabulary size: {len(word_counts):,}")

    words, frequencies = zip(*word_counts.most_common(15))
    word_cloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        random_state=RANDOM_STATE,
    ).generate_from_frequencies(dict(word_counts.most_common(200)))

    _, (bar_ax, cloud_ax) = plt.subplots(2, 1, figsize=(12, 10))
    bar_ax.barh(words, frequencies)
    bar_ax.invert_yaxis()
    bar_ax.set_xlabel("Occurrences")
    bar_ax.ticklabel_format(style="plain", axis="x")

    cloud_ax.imshow(word_cloud, interpolation="bilinear")
    cloud_ax.axis("off")

    plt.tight_layout()
    plt.show()
