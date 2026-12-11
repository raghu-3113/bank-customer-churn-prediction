from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Studio | Banking analytics", page_icon="🏦", layout="wide")

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.pkl"

DEFAULT = {
    "credit": 650, "age": 35, "tenure": 5, "balance": 50000.0,
    "products": 2, "card": "No", "membership": "Inactive", "salary": 100000.0,
    "gender": "Female", "country": "France",
}

PROFILES = {
    "Baseline": {},
    "Long-time active customer": {
        "credit": 760, "age": 39, "tenure": 8, "balance": 25000.0,
        "products": 2, "card": "Yes", "membership": "Active", "salary": 85000.0,
        "gender": "Male", "country": "France",
    },
    "New inactive customer": {
        "credit": 570, "age": 54, "tenure": 1, "balance": 110000.0,
        "products": 1, "card": "Yes", "membership": "Inactive", "salary": 72000.0,
        "gender": "Female", "country": "Germany",
    },
    "New customer with no balance": {
        "credit": 690, "age": 27, "tenure": 0, "balance": 0.0,
        "products": 1, "card": "No", "membership": "Active", "salary": 45000.0,
        "gender": "Female", "country": "Spain",
    },
}


@st.cache_resource
def load_model():
    # This Random Forest was trained on unscaled features.
    return joblib.load(MODEL_PATH)


def apply_profile():
    st.session_state.update(DEFAULT | PROFILES[st.session_state["profile"]])
    st.session_state.pop("result", None)


def score(model, features):
    ordered = features.loc[:, model.feature_names_in_]
    churn_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(ordered)[0][churn_index])
    return probability, int(model.predict(ordered)[0])


def risk_band(probability):
    if probability < 0.30:
        return "Low", "🟢"
    if probability < 0.60:
        return "Medium", "🟠"
    return "High", "🔴"


for key, value in DEFAULT.items():
    st.session_state.setdefault(key, value)

model = load_model()
with st.sidebar:
    st.markdown("### Customer simulator")
    st.selectbox(
        "Load a sample profile", list(PROFILES), key="profile", on_change=apply_profile,
        help="These are synthetic examples. You can edit any field after loading one.",
    )
    st.divider()
    st.markdown("#### Customer")
    country = st.selectbox("Country", ["France", "Germany", "Spain"], key="country")
    age = st.slider("Age", 18, 92, key="age")
    gender = st.selectbox("Gender (dataset categories)", ["Female", "Male"], key="gender")
    credit = st.slider("Credit Score", 300, 900, key="credit")
    salary = st.number_input("Estimated Salary", min_value=0.0, step=1000.0, key="salary")
    st.markdown("#### Bank relationship")
    tenure = st.slider("Tenure (years)", 0, 10, key="tenure")
    balance = st.number_input("Balance", min_value=0.0, step=1000.0, key="balance")
    products = st.slider("Products held", 1, 4, key="products")
    card = st.selectbox("Credit card", ["No", "Yes"], key="card")
    membership = st.radio("Membership", ["Active", "Inactive"], key="membership", horizontal=True)

features = pd.DataFrame([{
    "CreditScore": credit,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": products,
    "HasCrCard": int(card == "Yes"),
    "IsActiveMember": int(membership == "Active"),
    "EstimatedSalary": salary,
    "Geography_Germany": int(country == "Germany"),
    "Geography_Spain": int(country == "Spain"),
    "Gender_Male": int(gender == "Male"),
    "BalanceSalaryRatio": balance / (salary + 1),
    "TenureAgeRatio": tenure / (age + 1),
    "ProductsPerBalance": products / (balance + 1),
}])
fingerprint = tuple(features.iloc[0])

st.caption("BANK CUSTOMER CHURN  /  PORTFOLIO DEMO")
st.title("Churn Studio")
st.write("Explore how a Random Forest estimates whether a bank customer might leave.")
st.caption("Use synthetic inputs only. This demo is not intended for banking decisions.")

summary, output = st.columns([1, 1.65], gap="large")
with summary:
    with st.container(border=True):
        st.subheader("Customer snapshot")
        st.markdown(f"**{country}** · {age} years old · {membership} member")
        st.write(f"Balance: **${balance:,.2f}**")
        st.write(f"Credit score: **{credit}** · Products: **{products}**")
        tenure_label = "year" if tenure == 1 else "years"
        st.write(f"Tenure: **{tenure} {tenure_label}** · Credit card: **{card}**")
        st.caption("Edit the sidebar or select another sample profile.")

with output:
    with st.container(border=True):
        st.subheader("Churn risk")
        if st.button("Predict Churn Risk", type="primary", width="stretch"):
            probability, prediction = score(model, features)
            st.session_state["result"] = (fingerprint, probability, prediction)

        result = st.session_state.get("result")
        if result is None:
            st.info("Load or edit a profile, then run a prediction to see its score and risk band.")
        elif result[0] != fingerprint:
            st.info("The profile has changed. Run the prediction again to update the result.")
        else:
            _, probability, prediction = result
            band, icon = risk_band(probability)
            metrics = st.columns(3)
            metrics[0].metric("Churn probability", f"{probability:.2%}")
            metrics[1].metric("Risk band", f"{icon} {band}")
            metrics[2].metric("Model prediction", "Churn" if prediction else "Stay")
            st.progress(probability, text="Estimated churn probability")
            st.caption("Demo bands: low under 30%, medium 30–59.99%, high 60% or more. "
                       "Risk bands and the model’s class prediction are calculated separately.")

if result is not None and result[0] == fingerprint:
    compare, details = st.tabs(["Compare a scenario", "Model details"])
    with compare:
        st.subheader("What if one detail changed?")
        scenario = st.selectbox("Change one input", ["Membership", "Products held", "Credit score"])
        trial = features.copy()
        if scenario == "Membership":
            value = st.radio("Scenario membership", ["Active", "Inactive"],
                             index=int(membership == "Active"), horizontal=True)
            trial.loc[0, "IsActiveMember"] = int(value == "Active")
        elif scenario == "Products held":
            value = st.slider("Scenario products", 1, 4, 2)
            trial.loc[0, "NumOfProducts"] = value
            trial.loc[0, "ProductsPerBalance"] = value / (balance + 1)
        else:
            value = st.slider("Scenario credit score", 300, 900, min(credit + 50, 900))
            trial.loc[0, "CreditScore"] = value

        trial_probability, _ = score(model, trial)
        delta = (trial_probability - probability) * 100
        current, changed = st.columns(2)
        current.metric("Current profile", f"{probability:.2%}")
        changed.metric("Scenario", f"{trial_probability:.2%}", f"{delta:+.2f} pp",
                       delta_color="inverse", help="pp means percentage points.")
        st.caption("Only the selected input and any directly related derived feature change. "
                   "This compares model outputs and does not estimate the effect of a real intervention.")

    with details:
        st.subheader("Global feature importance")
        st.caption("Overall importance across the Random Forest, not reasons for this individual score. "
                   "The repository’s training notebook contains separate SHAP analysis.")
        importance = pd.Series(model.feature_importances_, index=model.feature_names_in_)
        top = importance.nlargest(8).sort_values()
        fig, ax = plt.subplots(figsize=(8.4, 3.65), layout="constrained")
        ax.barh(top.index, top.values, color="#0F766E")
        ax.set_xlabel("Random Forest importance")
        ax.xaxis.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
        with st.expander("Show encoded inputs"):
            st.dataframe(features, hide_index=True)
