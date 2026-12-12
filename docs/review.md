# Engineering review and interview guide

Reviewed baseline [65ff80a](https://github.com/raghu-3113/bank-customer-churn-prediction/commit/65ff80ae6c81e5323a0b6a2b948351a12898d30c). The work preserves the existing Streamlit entry point, original author, forest, baseline scaler, reports and hosting platform.

## Priorities and results

| Priority | Before | After |
|---|---|---|
| 1. Reproduce scores | Training and dashboard duplicated transforms. The notebook used df_original and risk_scores before assignment. | One validated encoder covers training, baseline and scenarios. Fresh notebook execution succeeded. All 2,000 holdout scores matched the deployed artifact. |
| 2. Protect inputs | The notebook preview exposed names and identifiers. Model loading trusted any replacement file. | Cleared saved cell outputs, removed the raw preview, excluded identifiers, ignored local CSVs and verified model bytes before loading. |
| 3. Interpret performance | Accuracy obscured missed churners. SHAP received both classes. | Added five-fold comparison, precision and recall at three cutoffs, Brier score, average precision and class-1 SHAP on a seeded sample of 250. |
| 4. Explain a profile | Static global importance could be mistaken for an individual explanation. | Separate scenario, individual path and global performance views. One forest probability pass per score also supplies the class. |
| 5. Ship reliably | Notebook libraries and unused XGBoost installed with the app. Three dashboard tests ran manually. | Pinned direct dependencies, isolated notebook packages, added CI and expanded to twelve tests. |

The review found no app credentials in tracked source. The original dataset contains personal fields. Do not redistribute it or commit executed notebooks. Cleaning current files does not remove data from Git history. The owner should review historical notebook outputs and the sharing permissions of the original Drive file. No history was rewritten.

## Interview questions

**Why keep the existing forest?** The baseline is easier to interpret, but the forest handles nonlinear relationships between account activity, age and products. It improved mean training-fold ROC AUC from 0.770 to 0.861. Reproducing every held-out score made it possible to improve the software without replacing the deployed model.

**How do you prevent leakage?** Require one row per customer. Select a fixed set of predictors and discard the target, identifiers and year. The ratios operate on one row at a time. Fit the scaler inside the logistic regression pipeline for each training fold. If additional years become available, validate chronologically and group customers appropriately.

**What would you tell a retention manager?** Lowering the cutoff from 50% to 30% flags 210 more people and finds 82 additional churners on this test set. The other 128 stayed. Estimate contact costs, customer impact and the incremental benefit of an offer before deciding. Choose a threshold on validation data and reserve fresh data for the final estimate.

**How does the explanation work?** Each tree begins at its root churn share. At every split, assign the change in share to the splitting feature. Summing those changes telescopes to the leaf share minus the root share. Averaging across trees gives the forest score minus the average root share. Split order matters. The offline notebook uses TreeSHAP for a separate analysis.

**Why can a medium-risk profile predict churn?** A 55% score exceeds the model's 50% decision cutoff but falls below the 60% high band. Neither cutoff demonstrates that a retention offer would work.

**What would production require?** Document data rights and feature timestamps, assess performance by group, verify calibration, monitor drift, establish an approval process for artifacts and collect prospective outcomes. A checksum detects accidental replacement but cannot protect against someone changing both the file and its expected hash.

## Change inventory

Added
- `audit.py`, `docs/audit.md`, `tests/test_audit.py`
- `.github/workflows/tests.yml`, `.gitignore`, `requirements-analysis.txt`
- `evaluate.py`, `streamlit_app/scoring.py`, `tests/test_scoring.py`
- `Screenshots/explanation.jpg`, `docs/review.md`

Modified
- `README.md`, `.streamlit/config.toml`, `requirements.txt`
- `notebooks/bank_churn_analysis.ipynb`, `streamlit_app/app.py`, `tests/test_dashboard.py`
- `Screenshots/dashboard.jpg`, `Screenshots/scenario-comparison.jpg`, `Screenshots/feature_importance.png`, `Screenshots/roc_curve.png`, `Screenshots/shap_summary.png`

No tracked files were deleted. Superseded screenshots were replaced in place.

## Suggested GitHub metadata

**Description** — Explore bank churn predictions with a Streamlit simulator, individual tree explanations and a reproducible comparison of Random Forest and logistic regression.

**Topics** — `customer-churn`, `banking`, `streamlit`, `scikit-learn`, `random-forest`, `explainable-ai`, `shap`, `classification`

## Suggested squash commit and pull request

**Make bank churn scoring reproducible and explain individual predictions**

This change shares preprocessing between training and Streamlit, verifies the saved model, and adds scenario analysis with individual explanations and threshold trade-offs. It preserves the deployed forest and adds a reproducible comparison against logistic regression.

Review the notebook from a clean kernel, run the twelve tests and compare the baseline and inactive profiles. The original dataset is required only for analysis. The public app remains on its configured deployment branch until release.
