import os
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(ROOT / "models" / "churn_model.pkl")

    def test_predictions_match_saved_model_for_each_country(self):
        for country in ("France", "Germany", "Spain"):
            with self.subTest(country=country):
                app = AppTest.from_file(
                    str(ROOT / "streamlit_app" / "app.py"), default_timeout=20
                )
                app.run()
                next(box for box in app.selectbox if box.label == "Country").set_value(
                    country
                )
                app.button[0].click().run()
                self.assertFalse(app.exception)
                row = pd.DataFrame(
                    [
                        {
                            "CreditScore": 650,
                            "Age": 35,
                            "Tenure": 5,
                            "Balance": 50000.0,
                            "NumOfProducts": 2,
                            "HasCrCard": 0,
                            "IsActiveMember": 0,
                            "EstimatedSalary": 100000.0,
                            "Geography_Germany": int(country == "Germany"),
                            "Geography_Spain": int(country == "Spain"),
                            "Gender_Male": 0,
                            "BalanceSalaryRatio": 50000 / 100001,
                            "TenureAgeRatio": 5 / 36,
                            "ProductsPerBalance": 2 / 50001,
                        }
                    ],
                    columns=self.model.feature_names_in_,
                )
                expected = self.model.predict_proba(row)[0][
                    list(self.model.classes_).index(1)
                ]
                self.assertEqual(app.metric[0].value, f"{expected:.2%}")

    def test_zero_balance_and_salary_from_another_directory(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as working_dir:
            try:
                os.chdir(working_dir)
                app = AppTest.from_file(
                    str(ROOT / "streamlit_app" / "app.py"), default_timeout=20
                ).run()
                for field in app.number_input:
                    self.assertEqual(field.min, 0.0)
                    field.set_value(0.0)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.metric[0].value.endswith("%"))
            finally:
                os.chdir(original)

    def test_credit_scenario_and_validation_table(self):
        app = AppTest.from_file(
            str(ROOT / "streamlit_app" / "app.py"), default_timeout=20
        ).run()
        next(box for box in app.selectbox if box.label == "Change one input").set_value(
            "Credit score"
        ).run()
        next(
            field for field in app.slider if field.label == "Scenario credit score"
        ).set_value(650).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, app.metric[-1].value)
        self.assertEqual(app.dataframe[-1].value["Flagged"].tolist(), [427, 217, 163])

    def test_presets_and_what_if_keep_baseline_independent(self):
        app = AppTest.from_file(
            str(ROOT / "streamlit_app" / "app.py"), default_timeout=20
        ).run()
        preset = next(
            box for box in app.selectbox if box.label == "Load a sample profile"
        )
        preset.set_value("New inactive customer").run()
        self.assertEqual(
            next(box for box in app.selectbox if box.label == "Country").value,
            "Germany",
        )
        self.assertEqual(
            next(slider for slider in app.slider if slider.label == "Age").value, 54
        )
        app.button[0].click().run()
        baseline = app.metric[0].value
        self.assertNotEqual(
            next(metric for metric in app.metric if metric.label == "Scenario").value,
            baseline,
        )
        comparison = next(
            box for box in app.selectbox if box.label == "Change one input"
        )
        comparison.set_value("Products held").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, baseline)
        self.assertEqual(
            next(
                slider for slider in app.slider if slider.label == "Products held"
            ).value,
            1,
        )
        next(box for box in app.selectbox if box.label == "Country").set_value(
            "Spain"
        ).run()
        self.assertFalse(app.metric)
        self.assertTrue(any("profile has changed" in info.value for info in app.info))


if __name__ == "__main__":
    unittest.main()
