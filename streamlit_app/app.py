from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI Bank Churn Dashboard",
    layout="wide"
)

# ---------------- LOAD MODEL ---------------- #

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.pkl"


@st.cache_resource
def load_model():
    # The training notebook exports the Random Forest fitted on unscaled inputs.
    # The separately saved scaler was only used for the logistic regression baseline.
    return joblib.load(MODEL_PATH)


model = load_model()

# ---------------- TITLE ---------------- #

st.title("🏦 AI-Powered Bank Customer Churn Prediction System")

st.markdown("""
This intelligent banking analytics system predicts customer churn probability and generates risk scores to support proactive retention strategies.
""")

st.markdown("---")

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("Customer Input Features")

credit_score = st.sidebar.slider("Credit Score", 300, 900, 650)

age = st.sidebar.slider("Age", 18, 92, 35)

tenure = st.sidebar.slider("Tenure", 0, 10, 5)

balance = st.sidebar.number_input("Balance", min_value=0.0, value=50000.0)

num_products = st.sidebar.slider("Number of Products", 1, 4, 2)

has_card = st.sidebar.selectbox("Has Credit Card", [0, 1])

is_active = st.sidebar.selectbox("Is Active Member", [0, 1])

salary = st.sidebar.number_input("Estimated Salary", min_value=0.0, value=100000.0)

gender = st.sidebar.selectbox("Gender (dataset categories)", ["Female", "Male"])

country = st.sidebar.selectbox("Country", ["France", "Germany", "Spain"])

# ---------------- FEATURE ENGINEERING ---------------- #

balance_salary_ratio = balance / (salary + 1)

tenure_age_ratio = tenure / (age + 1)

products_per_balance = num_products / (balance + 1)

# ---------------- INPUT DATAFRAME ---------------- #

input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_products],
    "HasCrCard": [has_card],
    "IsActiveMember": [is_active],
    "EstimatedSalary": [salary],
    "Geography_Germany": [int(country == "Germany")],
    "Geography_Spain": [int(country == "Spain")],
    "Gender_Male": [int(gender == "Male")],
    "BalanceSalaryRatio": [balance_salary_ratio],
    "TenureAgeRatio": [tenure_age_ratio],
    "ProductsPerBalance": [products_per_balance]
})

# ---------------- CUSTOMER PROFILE SECTION ---------------- #

col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Customer Profile")

    st.write(f"**Credit Score:** {credit_score}")
    st.write(f"**Age:** {age}")
    st.write(f"**Balance:** ${balance:,.2f}")
    st.write(f"**Products:** {num_products}")

with col2:
    st.subheader("📊 Engagement Metrics")

    st.write(f"**Active Member:** {is_active}")
    st.write(f"**Has Credit Card:** {has_card}")
    st.write(f"**Estimated Salary:** ${salary:,.2f}")
    st.write(f"**Tenure:** {tenure} years")

# ---------------- PREDICTION ---------------- #

if st.button("Predict Churn Risk"):

    model_input = input_data.loc[:, model.feature_names_in_]
    prediction = model.predict(model_input)[0]
    churn_index = list(model.classes_).index(1)
    probability = model.predict_proba(model_input)[0][churn_index]

    # ---------------- RISK CATEGORY ---------------- #

    if probability < 0.3:
        risk = "🟢 Low Risk"

    elif probability < 0.6:
        risk = "🟠 Medium Risk"

    else:
        risk = "🔴 High Risk"

    st.markdown("---")

    st.subheader("📈 Prediction Results")

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric(
            label="Churn Probability",
            value=f"{probability:.2%}"
        )

    with metric2:
        st.metric(
            label="Risk Category",
            value=risk
        )

    # ---------------- PREDICTION MESSAGE ---------------- #

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")

    else:
        st.success("✅ Customer is likely to stay.")

    # ---------------- FEATURE IMPORTANCE ---------------- #

    st.caption("Risk bands are demo thresholds: low < 30%, medium < 60%, high ≥ 60%. "
               "The churn label is the model’s separate class prediction.")

    st.markdown("---")

    st.subheader("🔍 Global Feature Importance")
    st.caption("Overall Random Forest feature importance, not an explanation of this "
               "customer’s prediction. See the training notebook for SHAP analysis.")

    importance_df = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    fig, ax = plt.subplots(figsize=(8,5))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

# ---------------- INPUT SUMMARY ---------------- #

st.markdown("---")

st.subheader("🧾 Customer Input Summary")

st.write(input_data)
