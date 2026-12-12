import unittest

import numpy as np
import pandas as pd

from audit import summaries


class AuditTests(unittest.TestCase):
    def test_alignment_thresholds_and_empty_denominators(self):
        profiles = pd.DataFrame(
            {
                "Age": [18, 34, 35, 92],
                "Gender": ["Female", "Female", "Male", "Male"],
                "Geography": ["Spain", "Spain", "France", "France"],
            }
        )
        actual = pd.Series([0, 1, 0, 1], index=[3, 1, 2, 0])
        scores = np.array([1, 0.5, 0, 0.6])
        gender, country, age, bands = summaries(profiles, actual, scores)
        for result in [gender, country, age, bands]:
            self.assertEqual(result["count"].sum(), 4)
            self.assertEqual(result.misses.sum(), 1)
            self.assertEqual(result.false_alarms.sum(), 1)
        self.assertEqual(age.loc["18–34", "FNR"], 0.5)
        self.assertTrue(pd.isna(country.loc["France", "FNR"]))
        self.assertTrue(pd.isna(gender.loc["Female", "FPR"]))
        self.assertEqual(bands.loc[">40–60%", "count"], 2)

    def test_no_saved_notebook_outputs(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        for path in (root / "notebooks").glob("*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                self.assertFalse(
                    cell.get("outputs"), "Clear notebook outputs before committing."
                )
