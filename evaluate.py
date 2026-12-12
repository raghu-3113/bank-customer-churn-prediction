"""Reproduce the experiment without overwriting the deployed model."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from streamlit_app.scoring import encode, load_model

DATA = Path(__file__).parent / "data/bank_churn.csv"


def load_data(path: Path = DATA) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.CustomerId.isna().any() or not frame.CustomerId.is_unique:
        raise ValueError("Expected one row per customer.")
    if set(frame.Exited) != {0, 1}:
        raise ValueError("Exited must contain both binary labels.")
    return frame.drop(columns=["CustomerId", "Surname", "Year"], errors="ignore")


def split(frame):
    return train_test_split(
        encode(frame),
        frame.Exited,
        test_size=0.2,
        random_state=42,
        stratify=frame.Exited,
    )


def candidates():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42
        ),
    }


def main():
    print("Data SHA-256", sha256(DATA.read_bytes()).hexdigest())
    train, test, y, actual = split(load_data())
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in candidates().items():
        cv = cross_val_score(model, train, y, cv=folds, scoring="roc_auc")
        print(name, "CV AUC mean and SD", cv.mean(), cv.std())
        scores = model.fit(train, y).predict_proba(test)[:, 1]
        print(
            "Test AUC, average precision, Brier",
            roc_auc_score(actual, scores),
            average_precision_score(actual, scores),
            brier_score_loss(actual, scores),
        )
        for threshold in (0.3, 0.5, 0.6):
            predicted = scores > threshold
            print(
                "Above",
                threshold,
                "TN FP FN TP",
                confusion_matrix(actual, predicted).ravel(),
                "precision recall F1",
                precision_recall_fscore_support(
                    actual, predicted, average="binary", zero_division=0
                )[:3],
            )
        if isinstance(model, RandomForestClassifier):
            saved = load_model().predict_proba(test)[:, 1]
            print(
                "Max absolute difference from saved forest",
                np.max(np.abs(saved - scores)),
            )


if __name__ == "__main__":
    main()
