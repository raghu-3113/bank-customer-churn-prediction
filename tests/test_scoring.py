import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from evaluate import load_data
from streamlit_app import scoring


class ScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = scoring.load_model()
        cls.row = pd.DataFrame(
            [
                {
                    "CreditScore": 650,
                    "Geography": "France",
                    "Gender": "Female",
                    "Age": 35,
                    "Tenure": 5,
                    "Balance": 50000.0,
                    "NumOfProducts": 2,
                    "HasCrCard": 0,
                    "IsActiveMember": 0,
                    "EstimatedSalary": 100000.0,
                }
            ]
        )

    def test_contract_excludes_leakage(self):
        encoded = scoring.encode(
            self.row.assign(Exited=1, Year=2025, CustomerId=42, Surname="Test")
        )
        self.assertEqual(list(encoded), list(self.model.feature_names_in_))
        self.assertEqual(encoded.ProductsPerBalance.item(), 2 / 50001)
        self.assertEqual(encoded.TenureAgeRatio.item(), 5 / 36)

    def test_malformed_inputs(self):
        for key, value in [
            ("Age", 19.5),
            ("Tenure", -1),
            ("Balance", float("inf")),
            ("Gender", None),
            ("Geography", "Unknown"),
            ("CreditScore", "650"),
            ("EstimatedSalary", float("nan")),
            ("NumOfProducts", 0),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                scoring.encode(self.row.assign(**{key: value}))
        with self.assertRaises(ValueError):
            scoring.encode(self.row.drop(columns="Balance"))

    def test_bands(self):
        self.assertEqual(
            [scoring.risk_band(x) for x in [0, 0.299, 0.3, 0.599, 0.6, 1]],
            ["Low", "Low", "Medium", "Medium", "High", "High"],
        )
        with self.assertRaises(ValueError):
            scoring.risk_band(float("nan"))

    def test_explanation_reconstructs_scores_and_classes(self):
        for row in (
            self.row,
            self.row.assign(Balance=0, EstimatedSalary=0),
            self.row.assign(Age=54, Geography="Germany", NumOfProducts=1),
        ):
            base, parts = scoring.contributions(self.model, row)
            score = scoring.probabilities(self.model, row)[0]
            self.assertAlmostEqual(base + parts.sum(), score, places=12)
            self.assertEqual(
                int(score > 0.5), self.model.predict(scoring.encode(row))[0]
            )

    def test_invalid_file_never_deserialized(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(scoring.joblib, "load") as load,
        ):
            path = Path(tmp) / "invalid.pkl"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                scoring.load_model(path)
            load.assert_not_called()

    def test_duplicate_customers_and_invalid_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            for ids, labels in [([1, 1], [0, 1]), ([1, 2], [1, 2])]:
                pd.DataFrame({"CustomerId": ids, "Exited": labels}).to_csv(
                    path, index=False
                )
                with self.assertRaises(ValueError):
                    load_data(path)
