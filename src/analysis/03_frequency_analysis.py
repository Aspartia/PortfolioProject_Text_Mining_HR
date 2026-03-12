import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from nltk.corpus import wordnet as wn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    PREPROCESSED_PKL,
    FREQ_CSV,
    WORDCLOUD_PNG,
    TOP_WORDS_PNG,
    N_TOP_WORDS,
)


def ensure_wordnet() -> None:
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")


def get_top_words(text_series: pd.Series, top_n: int = 20) -> pd.DataFrame:
    all_tokens = " ".join(text_series.dropna().astype(str)).split()
    counter = Counter(all_tokens)
    top_words = counter.most_common(top_n)
    return pd.DataFrame(top_words, columns=["word", "count"])


def get_synonyms(word: str, max_synonyms: int = 10):
    synonyms = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name().replace("_", " "))
    synonyms.discard(word)
    return sorted(list(synonyms))[:max_synonyms]


def main() -> int:
    ensure_wordnet()

    if not PREPROCESSED_PKL.exists():
        raise FileNotFoundError(f"Missing input: {PREPROCESSED_PKL}")

    df = pd.read_pickle(PREPROCESSED_PKL)
    top_words_df = get_top_words(df["clean_resume_text"], top_n=N_TOP_WORDS)
    top_words_df["synonyms"] = top_words_df["word"].apply(get_synonyms)
    top_words_df.to_csv(FREQ_CSV, index=False)

    # Word cloud
    full_text = " ".join(df["clean_resume_text"].dropna().astype(str))
    wc = WordCloud(width=1200, height=600, background_color="white").generate(full_text)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(WORDCLOUD_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    # Top words bar chart
    plt.figure(figsize=(10, 6))
    plt.bar(top_words_df["word"], top_words_df["count"])
    plt.title("Top Resume Keywords")
    plt.xlabel("Word")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(TOP_WORDS_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved top words: {FREQ_CSV}")
    print(f"[INFO] Saved word cloud: {WORDCLOUD_PNG}")
    print(f"[INFO] Saved top words chart: {TOP_WORDS_PNG}")
    return 0


if __name__ == "__main__":
    main()