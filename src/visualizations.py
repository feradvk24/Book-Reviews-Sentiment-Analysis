from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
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


def plot_feature_importance(model, ngram_size: int | None = None, top_n: int = 20) -> None:
    feature_names = model.named_steps["bow"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    feature_importance = pd.Series(coefficients, index=feature_names)

    if ngram_size is not None:
        feature_importance = feature_importance[feature_importance.index.str.count(" ") == ngram_size - 1]

    positive = feature_importance[feature_importance > 0].nlargest(top_n).sort_values()
    negative = feature_importance[feature_importance < 0].nsmallest(top_n).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    axes[0].barh(positive.index, positive.values, color="seagreen")
    axes[1].barh(negative.index, negative.values, color="indianred")
    axes[0].set(title="Positive sentiment", xlabel="Coefficient")
    axes[1].set(title="Negative sentiment", xlabel="Coefficient")
    fig.suptitle("All n-grams" if ngram_size is None else f"{ngram_size}-grams")
    plt.tight_layout()
    plt.show()
