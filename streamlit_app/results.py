
import streamlit as st
import pandas as pd

# ============================================================
# 1. PAGE HEADER
# ============================================================

st.title("Prediction Results")

st.markdown("""
Review claim predictions generated during your current
application session.
""")

st.divider()

# ============================================================
# 2. RETRIEVE PREDICTION HISTORY
# ============================================================

prediction_history = st.session_state.get(
    "prediction_history", []
)

if not prediction_history:

    st.info(
        "No predictions available yet. "
        "Visit Claim Prediction to generate your first prediction."
    )

    st.stop()

# ============================================================
# 3. SUMMARY METRICS
# ============================================================

results_df = pd.DataFrame(prediction_history)

total_predictions = len(results_df)

potential_denials = int(
    (results_df["predicted_class"] == 1).sum()
)

not_flagged = total_predictions - potential_denials

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Predictions",
    total_predictions
)

col2.metric(
    "Potential Denials",
    potential_denials
)

col3.metric(
    "Not Flagged as Denied",
    not_flagged
)

st.divider()

# ============================================================
# 4. PREDICTION HISTORY
# ============================================================

st.header("Prediction History")

display_columns = [
    "billed_amount",
    "age",
    "insurance_plan",
    "predicted_probability",
    "predicted_class"
]

display_df = results_df[display_columns].copy()

display_df["predicted_probability"] = (
    display_df["predicted_probability"] * 100
).round(2).astype(str) + "%"

display_df["predicted_class"] = (
    display_df["predicted_class"]
    .map({
        1: "Potential Denial",
        0: "Not Flagged as Denied"
    })
)

display_df = display_df.rename(columns={
    "billed_amount": "Billed Amount ($)",
    "age": "Member Age",
    "insurance_plan": "Insurance Plan",
    "predicted_probability": "Denial Probability",
    "predicted_class": "Prediction"
})

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Prediction history is stored in the current Streamlit "
    "session and is not permanently saved."
)

st.warning(
    "These predictions are exploratory outputs from a model "
    "trained on synthetic data. They must not be used for "
    "real-world insurance decisions."
)
