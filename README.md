# 🏦 AI-Powered Bank Customer Churn Prediction System

## 📌 Project Overview

This project develops an intelligent machine learning–based customer churn prediction and risk scoring system for the banking sector.

The system predicts whether a customer is likely to leave the bank and generates probability-based churn risk scores to support proactive customer retention strategies.

---

## 🎯 Objectives

### Primary Objectives
- Predict customer churn with high accuracy
- Generate churn probability scores
- Identify major churn drivers

### Secondary Objectives
- Improve customer retention strategies
- Reduce false-positive churn predictions
- Build explainable AI solutions for banking analytics

---

## 📊 Dataset Features

The dataset includes customer information such as:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Status
- Active Membership
- Estimated Salary

### Target Variable
- `Exited`
  - 1 → Customer churned
  - 0 → Customer retained

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Streamlit
- Joblib

---

## 📂 Dataset Information

The dataset used in this project contains customer demographic, financial, and engagement-related information for churn prediction analysis.

Dataset Link:  
https://drive.google.com/file/d/1TpMEWG4De0sD_P7_VJ7HtjT_89jlJHpQ/view

---

## 🧠 Machine Learning Models

### Baseline Model
- Logistic Regression

### Advanced Model
- Random Forest Classifier

---

## 📈 Features Implemented

### Data Preprocessing
- Missing value handling
- Feature encoding
- Feature scaling

### Feature Engineering
- Balance-to-Salary Ratio
- Tenure-Age Ratio
- Products-per-Balance Ratio

### Model Evaluation
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

### Explainable AI
- Feature Importance Analysis
- SHAP Explainability

### Risk Scoring System
- Low Risk
- Medium Risk
- High Risk

---

## 📊 Exploratory Data Analysis

Key analyses performed:
- Customer churn distribution
- Age distribution by churn
- Balance vs churn
- Active membership analysis
- Correlation heatmap

---

## 🌐 Streamlit Dashboard

The dashboard shows overall Random Forest feature importance. The separate SHAP analysis is in [the training notebook](notebooks/bank_churn_analysis.ipynb); it is not a per-customer explanation in the dashboard.

### Try it

1. Load a synthetic customer profile or edit the sidebar controls.
2. Select **Predict Churn Risk** to see the score and risk band.
3. In **Compare a scenario**, change one input and see the difference in percentage points.
4. Open **Model details** to see global feature importance and the encoded inputs.

Scenario results describe the model's behavior, not the effect of a real customer intervention.

### Churn Studio in action

#### Dashboard and risk result
![Churn Studio showing a synthetic customer and a high-risk prediction](Screenshots/dashboard.jpg)

#### What-if comparison
![Credit-score scenario showing the original and revised churn probabilities](Screenshots/scenario-comparison.jpg)

### Model evaluation plots

#### Roc Curve
![Roc Curve](Screenshots/roc_curve.png)

#### Feature Importance
![Feature Importance](Screenshots/feature_importance.png)

#### SHAP Explainability
![SHAP](Screenshots/shap_summary.png)

---

## 🚀 Live Streamlit Deployment

Live AI Dashboard:  
https://bank-customer-churn-prediction-zehbhebulm3jrxfhnstjvy.streamlit.app/

---

## 📂 Project Structure

```bash
Bank_Customer_Churn_Project
│
├── models
├── notebooks
├── streamlit_app
├── reports
├── outputs
├── requirements.txt
└── README.md
```

---

## 🚀 Run the Project

### Clone Repository

```bash
git clone https://github.com/raghu-3113/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run Streamlit App

```bash
python -m streamlit run streamlit_app/app.py
```

The dashboard loads the included Random Forest model; no retraining is needed. It uses unscaled features, as in the notebook. The saved scaler is only for the logistic regression baseline. Use synthetic inputs in the public demo, not real customer data.

---

## 📌 Project Outcomes

- Developed a machine learning churn prediction system
- Generated explainable churn risk scores
- Built an interactive Streamlit dashboard
- Enabled proactive customer retention insights

---

## 👨‍💻 Author

Neelam Raghu Babu

- LinkedIn: https://www.linkedin.com/in/raghu-babu-654b96324/
- GitHub: https://github.com/raghu-3113
