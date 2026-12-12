"""Shared training and inference contract for the bank churn dataset."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path(__file__).resolve().parents[1] / "models/churn_model.pkl"
MODEL_SHA = "d630a2509b47b4496bc6411dc92ccfaca866ab560098b1322e9d88ac692068be"
RANGES = {
    "CreditScore": (300, 900),
    "Age": (18, 92),
    "Tenure": (0, 10),
    "Balance": (0, 1e9),
    "NumOfProducts": (1, 4),
    "HasCrCard": (0, 1),
    "IsActiveMember": (0, 1),
    "EstimatedSalary": (0, 1e9),
}
CATEGORIES = {"Geography": ("France", "Germany", "Spain"), "Gender": ("Female", "Male")}
FEATURES = [
    *RANGES,
    "Geography_Germany",
    "Geography_Spain",
    "Gender_Male",
    "BalanceSalaryRatio",
    "TenureAgeRatio",
    "ProductsPerBalance",
]


def encode(rows: pd.DataFrame) -> pd.DataFrame:
    """Validate raw profiles and exclude identifiers, year and target by construction."""
    if (
        rows.empty
        or not rows.columns.is_unique
        or not set(RANGES).union(CATEGORIES) <= set(rows)
    ):
        raise ValueError("Expected complete profiles with unique column names.")
    x = rows[list(RANGES)].copy()
    for name, (low, high) in RANGES.items():
        values = x[name]
        if (
            not pd.api.types.is_numeric_dtype(values)
            or values.isna().any()
            or not values.between(low, high).all()
        ):
            raise ValueError(f"{name} must be numeric and between {low} and {high}.")
        if name not in ("Balance", "EstimatedSalary") and (values % 1 != 0).any():
            raise ValueError(f"{name} must be an integer.")
    for name, choices in CATEGORIES.items():
        if not rows[name].isin(choices).all():
            raise ValueError(f"Unsupported {name} category.")
        for choice in choices[1:]:
            x[f"{name}_{choice}"] = rows[name].eq(choice).astype(int)
    x["BalanceSalaryRatio"] = x.Balance / (x.EstimatedSalary + 1)
    x["TenureAgeRatio"] = x.Tenure / (x.Age + 1)
    x["ProductsPerBalance"] = x.NumOfProducts / (x.Balance + 1)
    return x[FEATURES]


def load_model(path: Path = MODEL_PATH) -> RandomForestClassifier:
    """Only deserialize reviewed repository bytes. Never accept user pickles."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != MODEL_SHA:
        raise ValueError("Model checksum mismatch.")
    model = joblib.load(BytesIO(payload))
    if (
        not isinstance(model, RandomForestClassifier)
        or list(model.feature_names_in_) != FEATURES
        or list(model.classes_) != [0, 1]
    ):
        raise ValueError("Incompatible churn model.")
    return model


def probabilities(model: RandomForestClassifier, rows: pd.DataFrame) -> np.ndarray:
    scores = model.predict_proba(encode(rows))[:, 1]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid model probability.")
    return scores


def risk_band(score: float) -> str:
    if not 0 <= score <= 1:
        raise ValueError("Expected a probability.")
    return "Low" if score < 0.30 else "Medium" if score < 0.60 else "High"


def contributions(
    model: RandomForestClassifier, row: pd.DataFrame
) -> tuple[float, pd.Series]:
    """Average parent-to-child changes in churn share along each tree's path."""
    if len(row) != 1:
        raise ValueError("Explain exactly one profile.")
    values = encode(row).to_numpy(dtype=np.float32)
    changes = np.zeros(len(FEATURES))
    base = 0.0
    for estimator in model.estimators_:
        tree = estimator.tree_
        # sklearn 1.8 stores class proportions. Path indices follow tree preorder.
        path = estimator.decision_path(values).indices
        shares = tree.value[path, 0, 1]
        base += shares[0]
        np.add.at(changes, tree.feature[path[:-1]], np.diff(shares))
    count = len(model.estimators_)
    return base / count, pd.Series(changes / count, index=FEATURES)
