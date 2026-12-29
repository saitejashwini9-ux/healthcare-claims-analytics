
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# 1. LOAD MODEL ARTIFACTS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

@st.cache_resource
def load_model_artifacts():
    model = joblib.load(
        MODEL_DIR / "balanced_logistic_regression.pkl"
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.pkl"
    )

    feature_columns = joblib.load(
        MODEL_DIR / "feature_columns.pkl"
    )

    threshold = joblib.load(
        MODEL_DIR / "selected_classification_threshold.pkl"
    )

    return model, preprocessor, feature_columns, threshold


# ============================================================
# 2. PAGE HEADER
# ============================================================

st.title("Claim Denial Prediction")

st.markdown("""
Enter the claim details below to estimate the likelihood
of an insurance claim being denied by the trained ML model.
""")

st.divider()


# ============================================================
# 3. LOAD MODEL
# ============================================================

try:
    model, preprocessor, feature_columns, threshold = (
        load_model_artifacts()
    )

    st.success("Machine Learning model loaded successfully.")

except Exception as error:
    st.error(f"Unable to load model artifacts: {error}")
    st.stop()


# ============================================================
# 4. CLAIM INPUT FORM
# ============================================================

st.header("Enter Claim Information")

with st.form("claim_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        billed_amount = st.number_input(
            "Billed Amount ($)",
            min_value=0.01,
            value=250.00,
            step=10.00
        )

        age = st.number_input(
            "Member Age",
            min_value=1,
            max_value=120,
            value=45
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        region = st.selectbox(
            "Region",
            ["Central", "East", "North", "South", "West"]
        )

        insurance_plan = st.selectbox(
            "Insurance Plan",
            ["Basic", "Premium", "Standard"]
        )

    with col2:
        claim_year = st.number_input(
            "Claim Year",
            min_value=2020,
            max_value=2030,
            value=2025
        )

        claim_month = st.selectbox(
            "Claim Month",
            list(range(1, 13)),
            index=5
        )

        provider_id = st.selectbox(
            "Provider ID",
            list(range(201, 209))
        )

        diagnosis_id = st.selectbox(
            "Diagnosis ID",
            list(range(301, 311))
        )

        procedure_id = st.selectbox(
            "Procedure ID",
            list(range(401, 409))
        )

    submitted = st.form_submit_button(
        "Predict Claim Outcome",
        type="primary",
        use_container_width=True
    )


# ============================================================
# 5. GENERATE PREDICTION
# ============================================================

if submitted:

    claim_data = {
        "billed_amount": billed_amount,
        "age": age,
        "gender": gender,
        "region": region,
        "insurance_plan": insurance_plan,
        "claim_year": claim_year,
        "claim_month": claim_month,
        "provider_id": provider_id,
        "diagnosis_id": diagnosis_id,
        "procedure_id": procedure_id
    }

    input_df = pd.DataFrame(
        [claim_data],
        columns=feature_columns
    )

    processed_input = preprocessor.transform(input_df)

    probability = model.predict_proba(
        processed_input
    )[0][1]

    prediction = int(probability >= threshold)

        # Save prediction in the current Streamlit session
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    prediction_record = {
        **claim_data,
        "predicted_probability": float(probability),
        "predicted_class": prediction
    }

    st.session_state.prediction_history.append(
        prediction_record
    )

    st.divider()
    st.header("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Estimated Denial Probability",
            f"{probability:.2%}"
        )

    with col2:
        st.metric(
            "Decision Threshold",
            f"{threshold:.0%}"
        )

    if prediction == 1:
        st.error("Potential Denial")
        st.write(
            "The estimated denial probability is at or above "
            "the selected decision threshold."
        )
    else:
        st.success("Not Predicted as Denied")
        st.write(
            "The estimated denial probability is below "
            "the selected decision threshold."
        )

    st.caption(
        "This is an exploratory prediction using synthetic data. "
        "It must not be used to make real-world insurance decisions."
    )

    with st.expander("View Submitted Claim Details"):
        st.dataframe(input_df, use_container_width=True)
