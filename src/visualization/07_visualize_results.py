import sys
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    PREPROCESSED_PKL,
    CLASSIFICATION_PKL,
    CONFUSION_MATRIX_PNG,
    CLASS_DISTRIBUTION_PNG,
)


def main() -> int:
    if not PREPROCESSED_PKL.exists():
        raise FileNotFoundError(f"Missing input: {PREPROCESSED_PKL}")
    if not CLASSIFICATION_PKL.exists():
        raise FileNotFoundError(f"Missing input: {CLASSIFICATION_PKL}")

    df = pd.read_pickle(PREPROCESSED_PKL)
    results = joblib.load(CLASSIFICATION_PKL)

    # Class distribution
    class_counts = df["category"].value_counts()

    plt.figure(figsize=(10, 6))
    sns.barplot(x=class_counts.index, y=class_counts.values)
    plt.title("Resume Category Distribution")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(CLASS_DISTRIBUTION_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    # Confusion matrix
    cm = results["confusion_matrix"]
    labels = results["labels"]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Resume Classification Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved class distribution plot: {CLASS_DISTRIBUTION_PNG}")
    print(f"[INFO] Saved confusion matrix plot: {CONFUSION_MATRIX_PNG}")
    return 0


if __name__ == "__main__":
    main()