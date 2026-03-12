import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PREPROCESSED_PKL, SIMILARITY_CSV, SIMILARITY_PNG, TOP_K_SIMILARITY


def main() -> int:
    if not PREPROCESSED_PKL.exists():
        raise FileNotFoundError(f"Missing input: {PREPROCESSED_PKL}")

    df = pd.read_pickle(PREPROCESSED_PKL).copy()

    if "clean_job_description" not in df.columns:
        raise ValueError("Missing clean_job_description column.")

    job_text = df["clean_job_description"].astype(str)
    if job_text.str.strip().eq("").all():
        print("[WARN] No job description text found. Skipping similarity step.")
        return 0

    # Use first non-empty job description as reference
    reference_job = job_text[job_text.str.strip() != ""].iloc[0]

    corpus = [reference_job] + df["clean_resume_text"].astype(str).tolist()
    vectorizer = TfidfVectorizer(max_features=3000)
    tfidf = vectorizer.fit_transform(corpus)

    sim_scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    df["similarity_score"] = sim_scores

    out_cols = ["resume_text", "category", "similarity_score"]
    df[out_cols].sort_values("similarity_score", ascending=False).to_csv(SIMILARITY_CSV, index=False)

    plot_df = df[["category", "similarity_score"]].sort_values("similarity_score", ascending=False).head(TOP_K_SIMILARITY)

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(plot_df)), plot_df["similarity_score"])
    plt.title("Top Resume Similarity Scores")
    plt.xlabel("Resume Rank")
    plt.ylabel("Cosine Similarity")
    plt.tight_layout()
    plt.savefig(SIMILARITY_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved similarity scores: {SIMILARITY_CSV}")
    print(f"[INFO] Saved similarity plot: {SIMILARITY_PNG}")
    return 0


if __name__ == "__main__":
    main()