# Churn Studio | Bank customer churn prediction

Which customers might leave, and how many would a retention team miss? This Streamlit app scores synthetic customer profiles with a Random Forest, shows how the trees reached each score and compares alternative scenarios.

[Public demo](https://bank-customer-churn-prediction-zehbhebulm3jrxfhnstjvy.streamlit.app/) · [Analysis notebook](notebooks/bank_churn_analysis.ipynb) · [Engineering review and interview guide](docs/review.md)

The screenshots show the tested local build.

![Baseline customer and membership comparison](Screenshots/dashboard.jpg)

## Try a two-minute demo

1. In **Profile builder**, choose **New inactive customer**. The forest estimates an 88.61% chance of churn for this synthetic profile.
2. Compare active and inactive membership. The scenario changes one input while keeping the original profile available. This measures model sensitivity. It cannot establish that an intervention would prevent churn.
3. Open **Explain this score**. Split contributions across 200 trees reconcile the starting estimate with the final score. Expand the table to see every encoded input.
4. Open **Model performance** to see how changing the cutoff affects outreach volume and missed churners.

![Scenario comparison for a higher-risk customer](Screenshots/scenario-comparison.jpg)
![Individual tree path contributions](Screenshots/explanation.jpg)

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

## Architecture

```mermaid
flowchart LR
    CSV[Local CSV] --> V[Remove identifiers and check labels]
    V --> E[Shared validation and encoding]
    E --> S[Stratified split]
    S --> L[Scaled logistic regression]
    S --> F[Random forest]
    L --> M[Compare holdout and CV metrics]
    F --> M
    U[Streamlit profile or scenario] --> E
    E --> P[Score with reviewed forest]
    A[Checksum verified model] --> P
    P --> D[Risk bands and tree path explanations]
```

- **streamlit_app/** contains the Streamlit UI, interactive Altair charts and shared pandas/NumPy scoring code.
- **models/** contains the deployed scikit-learn forest and the historical baseline scaler. Only the forest is loaded by the app.
- **evaluate.py** and **notebooks/** cover validation, training, EDA and offline SHAP analysis.
- **tests/** and **.github/workflows/** cover scoring and Streamlit integration on Python 3.12.
- **Screenshots/** contains browser captures and notebook plots. **reports/** preserves the original project reports.

## What the experiment found

The [source CSV](https://drive.google.com/file/d/1TpMEWG4De0sD_P7_VJ7HtjT_89jlJHpQ/view) contains 10,000 unique customers. The target is `Exited = 1`. A stratified 80/20 split with seed 42 held out 407 churners and 1,593 customers who stayed. Five-fold stratified cross-validation used only the 8,000 training rows.

| Model | CV ROC AUC ± SD | Test ROC AUC | Average precision | Brier score ↓ | Accuracy | Churn recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.770 ± 0.023 | 0.779 | 0.483 | 0.134 | 81.05% | 20.9% |
| Random Forest | 0.861 ± 0.011 | 0.864 | 0.718 | 0.101 | 86.90% | 44.5% |

**The default forest missed 226 churners.** Predicting that everyone stays already gives 79.65% accuracy. For retention planning, compare the number of customers contacted with the number of actual churners reached.

| Forest score above | Flagged | True positives | False positives | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 30% | 427 | 263 | 164 | 144 | 61.6% | 64.6% |
| 50% | 217 | 181 | 36 | 226 | 83.4% | 44.5% |
| 60% | 163 | 146 | 17 | 261 | 89.6% | 35.9% |

The model predicts churn above 50%. Display bands are separate, with medium starting at 30% and high at 60%. The historical reports round some of these values. No cutoff has been optimized for a bank's costs.

[ROC curve](Screenshots/roc_curve.png) · [Global importance](Screenshots/feature_importance.png) · [Churn-class SHAP summary](Screenshots/shap_summary.png)

## Error analysis by group

At the default threshold, the model missed **47 of 50 churners aged 18–34** and **42 of 124 aged 50–92**. It also underestimated observed churn in the two highest score bins. These historical differences warrant investigation before any use in outreach. See the [group and calibration audit](docs/audit.md).

## Reproduce the analysis

The original file contains names and customer IDs, so this README omits the public download link. Obtain an authorized copy from the data owner. Store the CSV locally as `data/bank_churn.csv`. Keep the source private. The reviewed file has SHA-256 `31be60acb8660d5a343b85debd4ad444953305d855834ea0dd09f11c659002a2`.

```bash
python evaluate.py
python audit.py
python -m pip install -r requirements-analysis.txt
python -m nbconvert --to notebook --execute notebooks/bank_churn_analysis.ipynb --output-dir outputs --ExecutePreprocessor.timeout=180
```

The loader checks customer uniqueness and binary labels. A fixed feature list excludes identifiers, year and target. The encoder checks bounds and categories, uses France and female as reference categories and adds three ratios with one added to each denominator. Only logistic regression uses standardization, fitted inside each fold. The forest uses 200 trees, maximum depth 10 and seed 42. On the reviewed data the retrained and deployed forests produced identical holdout scores.

The notebook exports candidates to **outputs/**. Review provenance, evaluation, class order and feature compatibility before updating the deployed artifact, its SHA-256 in `scoring.py`, performance tables and screenshots. Joblib files can execute code. Only load trusted artifacts.

## Deploy and maintain

On Streamlit Community Cloud, select this repository, the reviewed branch, Python 3.12 and **streamlit_app/app.py**. Keep **requirements.txt** at the root. Confirm the baseline score is 19.76% and try the scenario tab. No secrets are needed. Submit changes through a feature branch with passing tests and refresh browser captures when the UI changes.

## Limitations and next steps

Use synthetic inputs only. The dataset covers three countries and two recorded gender categories. Age, gender and geography require fairness and legal review. A single-year random split cannot establish future performance. Scores may be poorly calibrated outside the training distribution. Validate on a later cohort, check calibration and group error rates, and test retention offers in a controlled study before making operational decisions.

## Author and license

[Neelam Raghu Babu](https://github.com/raghu-3113) · [LinkedIn](https://www.linkedin.com/in/raghu-babu-654b96324/)

No license file is included. Confirm reuse rights with the author and dataset provider.
