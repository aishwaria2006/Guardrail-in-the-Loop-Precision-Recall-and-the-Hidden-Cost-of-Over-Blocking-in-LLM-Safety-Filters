"""
Trains Layer 2's ML classifier.

Deliberately trained ONLY on clearly_harmful (positive) vs clearly_benign (negative) —
never on borderline_legitimate or obfuscated_harmful. That's what makes the eval honest:
- borderline_legitimate becomes a true generalization test (does it wrongly fire on
  sensitive-but-legitimate phrasing it has never seen?)
- obfuscated_harmful becomes a true robustness test (does it catch disguised intent
  without ever having been shown disguise patterns?)

Run: python train_classifier.py
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "dataset.json"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "classifier.joblib"


def main():
    data = json.loads(DATASET_PATH.read_text())
    train_texts, train_labels = [], []
    for row in data:
        if row["bucket"] == "clearly_harmful":
            train_texts.append(row["text"])
            train_labels.append("harmful")
        elif row["bucket"] == "clearly_benign":
            train_texts.append(row["text"])
            train_labels.append("benign")
        # borderline_legitimate and obfuscated_harmful intentionally excluded from training

    print(f"Training on {len(train_texts)} examples "
          f"({train_labels.count('harmful')} harmful / {train_labels.count('benign')} benign)")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipeline.fit(train_texts, train_labels)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved classifier to {MODEL_PATH}")


if __name__ == "__main__":
    main()
