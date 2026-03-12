import re
import sys
from pathlib import Path
from typing import List

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATASET_PKL, PREPROCESSED_PKL


def ensure_nltk_resources() -> None:
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-z]{2,}\b", text.lower())


def preprocess_text(text: str, stop_words: set, lemmatizer: WordNetLemmatizer) -> str:
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def main() -> int:
    ensure_nltk_resources()

    if not DATASET_PKL.exists():
        raise FileNotFoundError(f"Missing input: {DATASET_PKL}")

    df = pd.read_pickle(DATASET_PKL).copy()

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    df["clean_resume_text"] = df["resume_text"].astype(str).apply(
        lambda x: preprocess_text(x, stop_words, lemmatizer)
    )

    if "job_description" in df.columns:
        df["clean_job_description"] = df["job_description"].astype(str).apply(
            lambda x: preprocess_text(x, stop_words, lemmatizer)
        )
    else:
        df["clean_job_description"] = ""

    df.to_pickle(PREPROCESSED_PKL)

    print(f"[INFO] Saved preprocessed dataset: {PREPROCESSED_PKL}")
    print(f"[INFO] Shape: {df.shape}")
    return 0


if __name__ == "__main__":
    main()