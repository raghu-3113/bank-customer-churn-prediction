import logging

import altair as alt
import pandas as pd
import scoring
import streamlit as st

st.set_page_config(
    page_title="Churn Studio | Banking analytics",
    page_icon=":material/account_balance:",
    layout="wide",
)
logger = logging.getLogger(__name__)

DEFAULT = {
    "credit": 650,
    "age": 35,
    "tenure": 5,
    "balance": 50000.0,
    "products": 2,
    "card": "No",
    "membership": "Inactive",
    "salary": 100000.0,
    "gender": "Female",
    "country": "France",
}

PROFILES = {
    "Baseline": {},
    "Long-time active customer": {
        "credit": 760,
        "age": 39,
        "tenure": 8,
        "balance": 25000.0,
        "products": 2,
        "card": "Yes",
        "membership": "Active",
        "salary": 85000.0,
        "gender": "Male",
        "country": "France",
    },
    "New inactive customer": {
        "credit": 570,
        "age": 54,
        "tenure": 1,
        "balance": 110000.0,
        "products": 1,
        "card": "Yes",
        "membership": "Inactive",
        "salary": 72000.0,
        "gender": "Female",
        "country": "Germany",
    },
    "New customer with no balance": {
        "credit": 690,
        "age": 27,
        "tenure": 0,
        "balance": 0.0,
        "products": 1,
        "card": "No",
        "membership": "Active",
        "salary": 45000.0,
        "gender": "Female",
        "country": "Spain",
    },
}


@st.cache_resource
def load_model():
    return scoring.load_model()


def apply_profile():
    st.session_state.update(DEFAULT | PROFILES[st.session_state["profile"]])
    st.session_state.pop("result", None)


def chart(values, title, signed=False):
    data = values.rename_axis("Feature").reset_index(name="Value")
    plot = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=16)
        .encode(
            y=alt.Y(
                "Feature:N",
                sort=list(values.index),
                title=None,
                axis=alt.Axis(labelLimit=155),
            ),
            x=alt.X("Value:Q", axis=alt.Axis(format=".0%"), title=title),
            color=alt.condition(
                "datum.Value < 0",
                alt.value("#147968"),
                alt.value("#B74929" if signed else "#147968"),
            ),
            tooltip=[
                "Feature",
                alt.Tooltip("Value:Q", format="+.2%" if signed else ".2%"),
            ],
        )
    )
    st.altair_chart(plot.properties(height=len(values) * 32), width="stretch")


def profile_inputs():
    for key, value in DEFAULT.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.markdown("### :material/tune:  Profile builder")
        st.selectbox(
            "Load a sample profile",
            list(PROFILES),
            key="profile",
            on_change=apply_profile,
            help="These are synthetic examples. You can edit any field after loading one.",
        )
        st.divider()
        st.markdown("#### Customer")
        country = st.selectbox("Country", ["France", "Germany", "Spain"], key="country")
        age = st.slider("Age", 18, 92, key="age")
        gender = st.selectbox(
            "Gender (dataset categories)", ["Female", "Male"], key="gender"
        )
        credit = st.slider("Credit Score", 300, 900, key="credit")
        salary = st.number_input(
            "Estimated Salary", min_value=0.0, max_value=1e9, step=1000.0, key="salary"
        )
        st.markdown("#### Bank relationship")
        tenure = st.slider("Tenure (years)", 0, 10, key="tenure")
        balance = st.number_input(
            "Balance", min_value=0.0, max_value=1e9, step=1000.0, key="balance"
        )
        products = st.slider("Products held", 1, 4, key="products")
        card = st.selectbox("Credit card", ["No", "Yes"], key="card")
        membership = st.radio(
            "Membership", ["Active", "Inactive"], key="membership", horizontal=True
        )

    return pd.DataFrame(
        [
            {
                "CreditScore": credit,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": int(card == "Yes"),
                "IsActiveMember": int(membership == "Active"),
                "EstimatedSalary": salary,
                "Geography": country,
                "Gender": gender,
            }
        ]
    )


def compare(model, row, score):
    person = row.iloc[0]
    fields = {
        "Membership": "IsActiveMember",
        "Products held": "NumOfProducts",
        "Credit score": "CreditScore",
    }
    with st.container(border=True):
        controls, output = st.columns([1, 1.5], gap="large")
        with controls:
            choice = st.selectbox("Change one input", list(fields))
            field = fields[choice]
            current = int(person[field])
            if choice == "Membership":
                selection = st.radio(
                    "Scenario membership",
                    ["Active", "Inactive"],
                    index=current,
                    horizontal=True,
                )
                value = int(selection == "Active")
            elif choice == "Products held":
                value = st.slider("Scenario products", 1, 4, 2 if current != 2 else 1)
            else:
                value = st.slider(
                    "Scenario credit score",
                    300,
                    900,
                    current + 50 if current <= 850 else current - 50,
                )
        with output:
            trial = row.assign(**{field: value})
            changed = scoring.probabilities(model, trial)[0]
            left, right = st.columns(2)
            left.metric("Current profile", f"{score:.2%}")
            right.metric(
                "Scenario",
                f"{changed:.2%}",
                f"{100 * (changed - score):+.2f} pp",
                delta_color="inverse",
                help="pp means percentage points.",
            )
            left.progress(float(score))
            right.progress(float(changed))
    st.caption(
        "Only one input and its derived features change. The difference does not measure a causal effect."
    )


def explain(model, row, score):
    base, effects = scoring.contributions(model, row)
    st.write(
        f"The trees start at **{base:.2%}** on average and end at **{score:.2%}** "
        "for this profile. Each split adds or subtracts from the estimate."
    )
    effects = effects.reindex(effects.abs().sort_values(ascending=False).index)
    chart(effects.head(7), "Change in estimated churn probability", signed=True)
    st.caption(
        "Seven largest path contributions by magnitude. Orange raises the score and green lowers it. "
        "Split order and correlated inputs affect the attribution. These are associations."
    )
    with st.expander("Inspect all 14 model inputs and contributions"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Input": scoring.encode(row).iloc[0],
                    "Contribution (pp)": effects * 100,
                }
            )
        )


def model_details(model):
    st.subheader("Validation results")
    st.write(
        "On 2,000 held-out customers, the forest identified **181 of 407** churners "
        "at the default cutoff. It also flagged **36** customers who stayed."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Score above": ["30%", "50%", "60%"],
                "Flagged": [427, 217, 163],
                "Precision": ["61.6%", "83.4%", "89.6%"],
                "Recall": ["64.6%", "44.5%", "35.9%"],
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Historical test split · ROC AUC 0.864 · Lower cutoffs increase outreach volume. "
        "Evaluate costs and fairness before choosing a threshold."
    )
    st.subheader("Global feature importance")
    chart(
        pd.Series(model.feature_importances_, index=scoring.FEATURES).nlargest(8),
        "Share of impurity reduction",
    )
    st.caption(
        "Across 200 trees. Continuous inputs can receive disproportionate importance."
    )


def main():
    row = profile_inputs()
    person = row.iloc[0]
    fingerprint = tuple(person)
    st.badge(
        "RETAIL BANKING   /   MODEL EXPLORER",
        icon=":material/account_balance:",
        color="green",
    )
    st.title("Churn Studio")
    st.write("Estimate churn risk, compare a scenario and trace the model’s reasoning.")
    with st.container(border=True):
        summary, run = st.columns([2, 1], vertical_alignment="center")
        membership = "Active" if person.IsActiveMember else "Inactive"
        summary.markdown(
            f"**{person.Geography}  ·  Age {person.Age}  ·  {membership} member**"
        )
        summary.caption(
            f"Balance ${person.Balance:,.2f}  ·  Credit score {person.CreditScore}  ·  "
            f"Products {person.NumOfProducts}  ·  Tenure {person.Tenure} yr"
        )
        clicked = run.button(
            "Run prediction",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )
    model = load_model()
    if clicked or "result" not in st.session_state:
        st.session_state.result = fingerprint, scoring.probabilities(model, row)[0]
    result = st.session_state.result
    if not result or result[0] != fingerprint:
        st.info(
            "The profile has changed. Run the prediction again to update the result."
        )
        return
    score = result[1]
    left, mid, right = st.columns(3)
    left.metric(
        "Churn probability", f"{score:.2%}", border=True, icon=":material/speed:"
    )
    mid.metric(
        "Risk band",
        scoring.risk_band(score),
        border=True,
        icon=":material/layers:",
        help="Low below 30%, medium from 30% to below 60%, high from 60%.",
    )
    right.metric(
        "Model prediction",
        "Churn" if score > 0.5 else "Stay",
        border=True,
        icon=":material/account_tree:",
        help="The forest predicts churn above 50%.",
    )
    scenario, local, global_view = st.tabs(
        ["Compare scenarios", "Explain this score", "Model performance"]
    )
    with scenario:
        compare(model, row, score)
    with local:
        explain(model, row, score)
    with global_view:
        model_details(model)
    st.caption(
        "Synthetic profiles only  ·  Educational demo  ·  Do not use for banking decisions."
    )


try:
    main()
except (OSError, ValueError, ImportError, AttributeError):
    logger.exception("Churn analysis unavailable")
    st.error(
        "Unable to score this profile. Check the inputs, model file and installed versions."
    )
