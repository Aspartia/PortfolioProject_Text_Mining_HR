import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    PREPROCESSED_PKL,
    TOPICS_CSV,
    TOPIC_DISTRIBUTION_PNG,
    N_TOPICS,
    MAX_FEATURES,
    MAX_DF,
    MIN_DF,
)


def extract_topics(model, feature_names, n_top_words=10):
    topic_rows = []
    for topic_idx, topic in enumerate(model.components_):
        top_indices = topic.argsort()[-n_top_words:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        topic_rows.append({
            "topic_id": topic_idx,
            "top_words": ", ".join(top_words)
        })
    return pd.DataFrame(topic_rows)


def main() -> int:
    if not PREPROCESSED_PKL.exists():
        raise FileNotFoundError(f"Missing input: {PREPROCESSED_PKL}")

    df = pd.read_pickle(PREPROCESSED_PKL)

    vectorizer = CountVectorizer(
        max_features=MAX_FEATURES,
        max_df=MAX_DF,
        min_df=MIN_DF,
    )
    X = vectorizer.fit_transform(df["clean_resume_text"])

    lda = LatentDirichletAllocation(
        n_components=N_TOPICS,
        random_state=42,
    )
    topic_matrix = lda.fit_transform(X)

    topic_df = extract_topics(lda, vectorizer.get_feature_names_out(), n_top_words=10)
    topic_df.to_csv(TOPICS_CSV, index=False)

    dominant_topic = topic_matrix.argmax(axis=1)
    topic_counts = pd.Series(dominant_topic).value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(topic_counts.index.astype(str), topic_counts.values)
    plt.title("Dominant Topic Distribution")
    plt.xlabel("Topic")
    plt.ylabel("Document Count")
    plt.tight_layout()
    plt.savefig(TOPIC_DISTRIBUTION_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved topics: {TOPICS_CSV}")
    print(f"[INFO] Saved topic chart: {TOPIC_DISTRIBUTION_PNG}")
    return 0


if __name__ == "__main__":
    main()