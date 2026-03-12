import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    PREPROCESSED_PKL,
    CLASSIFICATION_PKL,
    TEST_SIZE,
    RANDOM_STATE,
    CV_FOLDS,
)


def main() -> int:
    if not PREPROCESSED_PKL.exists():
        raise FileNotFoundError(f"Missing input: {PREPROCESSED_PKL}")

    df = pd.read_pickle(PREPROCESSED_PKL).copy()

    X = df["clean_resume_text"].astype(str)
    y = df["category"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

    params = {
        "clf__C": [0.5, 1.0, 2.0],
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=params,
        cv=CV_FOLDS,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    results = {
        "best_params": grid.best_params_,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "labels": sorted(y.unique().tolist()),
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "best_model": best_model,
    }

    joblib.dump(results, CLASSIFICATION_PKL)

    print(f"[INFO] Saved classification results: {CLASSIFICATION_PKL}")
    print(f"[INFO] Best params: {grid.best_params_}")
    print(f"[INFO] Accuracy: {results['accuracy']:.4f}")
    print(f"[INFO] Weighted F1: {results['f1_weighted']:.4f}")
    return 0


if __name__ == "__main__":
    main()