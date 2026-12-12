"""Inspect historical errors and calibration without exporting individual scores."""

import numpy as np
import pandas as pd

from evaluate import load_data, split
from streamlit_app.scoring import load_model


def summaries(profiles, actual, scores):
    """Align by held-out index before grouping. Undefined rates remain missing."""
    rows = profiles.loc[actual.index, ["Gender", "Geography", "Age"]].copy()
    rows["Age band"] = pd.cut(
        rows.pop("Age"), [17, 34, 49, 92], labels=["18–34", "35–49", "50–92"]
    )
    rows["Score band"] = pd.cut(
        scores,
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        include_lowest=True,
        labels=["0–20%", ">20–40%", ">40–60%", ">60–80%", ">80–100%"],
    )
    rows["score"] = scores
    rows["actual"] = actual
    rows["miss"] = (actual == 1) & (scores <= 0.5)
    rows["false_alarm"] = (actual == 0) & (scores > 0.5)
    for dimension in ["Gender", "Geography", "Age band", "Score band"]:
        table = rows.groupby(dimension, observed=True).agg(
            count=("actual", "size"),
            churners=("actual", "sum"),
            mean_score=("score", "mean"),
            observed=("actual", "mean"),
            misses=("miss", "sum"),
            false_alarms=("false_alarm", "sum"),
        )
        table["FNR"] = table.misses / table.churners.replace(0, np.nan)
        table["FPR"] = table.false_alarms / (table["count"] - table.churners).replace(
            0, np.nan
        )
        yield table


if __name__ == "__main__":
    source = load_data()
    _, test, _, labels = split(source)
    predictions = load_model().predict_proba(test)[:, 1]
    for report in summaries(source, labels, predictions):
        print(report.to_string(float_format=lambda x: f"{x:.1%}"))
