# Bank customer churn prediction

A random forest correctly classified 86.9% of the test set but caught only 181 of the 407 customers who left. Lowering the threshold from 50% to 30% caught 82 more churners and added 128 false positives.

[Open Churn Studio](https://bank-customer-churn-prediction-zehbhebulm3jrxfhnstjvy.streamlit.app/) · [Analysis notebook](notebooks/bank_churn_analysis.ipynb) · [Error analysis](docs/audit.md)

![Customer profile and membership comparison](docs/images/dashboard.jpg)

## Using the dashboard

Choose **New inactive customer** in the sidebar. The model gives this example an 88.61% churn score. Switch membership to active in **Compare scenarios** to see how the score changes with the other inputs held fixed. This comparison can't tell us whether an offer would prevent churn.

**Explain this score** shows how each feature moves the prediction away from the average at the roots of the 200 trees. **Model performance** shows the trade-off between catching churners and contacting customers who would have stayed.

[Scenario example](docs/images/scenario_comparison.jpg) · [Prediction breakdown](docs/images/explanation.jpg)

## Check the demo link

Streamlit may put an idle demo to sleep. If you see a wake-up prompt, select it and wait for the dashboard to load.

On GitHub, **Actions → Check the demo link** opens the README link in a signed-out Chrome session. It checks for a churn score and opens **Model performance**. The same check runs when a pull request changes this README.

## Run locally

Use Python 3.12. The dashboard includes its trained model and requires no credentials or dataset.

```bash
git clone https://github.com/raghu-3113/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python -m streamlit run streamlit_app/app.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit.

## Model comparison

The dataset has 10,000 customers. A stratified 80/20 split (seed 42) put 407 churners and 1,593 customers who stayed in the test set. Five-fold cross-validation used only the 8,000 training rows.

| Model | CV ROC AUC ± SD | Test ROC AUC | Average precision | Brier score ↓ | Accuracy | Churn recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.770 ± 0.023 | 0.779 | 0.483 | 0.134 | 81.05% | 20.9% |
| Random Forest | 0.861 ± 0.011 | 0.864 | 0.718 | 0.101 | 86.90% | 44.5% |

Predicting that everyone stays would give 79.65% accuracy. The table shows how the decision threshold affects the number of people flagged for follow-up.

| Forest score above | Flagged | True positives | False positives | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 30% | 427 | 263 | 164 | 144 | 61.6% | 64.6% |
| 50% | 217 | 181 | 36 | 226 | 83.4% | 44.5% |
| 60% | 163 | 146 | 17 | 261 | 89.6% | 35.9% |

The classifier predicts churn above 50%. The dashboard labels scores from 30% to below 60% as medium risk and scores from 60% as high risk. These cutoffs are examples. Choosing one for outreach would require cost and outcome data.

[ROC curve](docs/images/roc_curve.png) · [Global importance](docs/images/feature_importance.png) · [Churn-class SHAP summary](docs/images/shap_summary.png)

## Error analysis by group

At the default threshold, the model missed **47 of 50 churners aged 18–34** and **42 of 124 aged 50–92**. It also underestimated observed churn in the two highest score bins. These historical differences warrant investigation before any use in outreach. See the [group and calibration audit](docs/audit.md).

## Reproduce the results

The app runs without the original data. To repeat the experiment, place an authorized copy of the CSV at `data/bank_churn.csv`. It contains customer identifiers and should stay out of Git.

```bash
python evaluate.py
python audit.py
python -m pip install -r requirements-analysis.txt
python -m nbconvert --to notebook --execute notebooks/bank_churn_analysis.ipynb --output-dir outputs --ExecutePreprocessor.timeout=180
```

- [evaluate.py](evaluate.py) checks for duplicate customer IDs and binary labels, compares both models and checks the saved forest against the retrained one. Their scores matched on all 2,000 test rows.
- [scoring.py](streamlit_app/scoring.py) builds the same 14 features for training and the app. It excludes identifiers, year and the target (`Exited`). The three ratios use balance, salary, tenure, age and product count. Each denominator includes an extra 1 to handle zeros.
- Logistic regression fits a standard scaler inside each fold. The forest uses unscaled inputs, 200 trees, a maximum depth of 10 and seed 42.
- [audit.py](audit.py) compares predicted and observed churn by score range and reports errors by age, gender and country.

The input CSV used for these results has SHA-256 `31be60acb8660d5a343b85debd4ad444953305d855834ea0dd09f11c659002a2`. The notebook writes candidate models to `outputs/`. Only load trusted joblib files. The app verifies the saved forest's checksum before loading it.

## Deployment

In Streamlit Community Cloud, select `main`, Python 3.12 or 3.14 and `streamlit_app/app.py`. The app uses the root `requirements.txt` and the model in `models/churn_model.pkl`. The baseline profile should return 19.76%.

Use synthetic profiles only. The data covers one year, three countries and two recorded gender categories. A random split cannot establish how the model will perform on future customers.

## Author and license

[Neelam Raghu Babu](https://github.com/raghu-3113) · [LinkedIn](https://www.linkedin.com/in/raghu-babu-654b96324/)

No license file is included. Confirm reuse rights with the author and dataset provider.
