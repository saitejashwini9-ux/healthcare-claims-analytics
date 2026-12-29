
import streamlit as st

# ============================================================
# 1. PAGE HEADER
# ============================================================

st.title("Model Insights")

st.markdown("""
Understand the performance, evaluation metrics, and limitations
of the Healthcare Claims Denial Prediction model.
""")

st.divider()

# ============================================================
# 2. MODEL INFORMATION
# ============================================================

st.header("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Model", "Logistic Regression")
col2.metric("Decision Threshold", "0.45")
col3.metric("Training Dataset", "5,000 Claims")

st.markdown("""
**Model type:** Balanced Logistic Regression

**Target variable:** Actual Denial

**Prediction objective:** Estimate the probability that a
healthcare insurance claim will be denied.
""")

st.divider()

# ============================================================
# 3. FINAL TEST METRICS
# ============================================================

st.header("Final Test Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "50.10%")
col2.metric("Precision", "26.57%")
col3.metric("Recall", "74.88%")
col4.metric("F1 Score", "39.22%")

st.caption(
    "Evaluation: Balanced Logistic Regression, threshold 0.45."
)

st.divider()

# ============================================================
# 4. METRIC INTERPRETATION
# ============================================================

st.header("Understanding Model Metrics")

with st.expander("Accuracy"):
    st.write("""
    Accuracy measures the percentage of all predictions
    that were correct.

    Model accuracy: 50.10%.
    """)

with st.expander("Precision"):
    st.write("""
    Precision measures how many claims predicted as denied
    were actually denied.

    Model precision: 26.57%.

    This means approximately 27 out of every 100 claims
    flagged as potentially denied were actually denied.
    """)

with st.expander("Recall"):
    st.write("""
    Recall measures how many actual denied claims were
    correctly identified by the model.

    Model recall: 74.88%.
    """)

with st.expander("F1 Score"):
    st.write("""
    F1 Score balances precision and recall.

    Model F1 Score: 39.22%.
    """)

st.divider()

# ============================================================
# 5. CONFUSION MATRIX
# ============================================================

st.header("Confusion Matrix")

st.markdown("""
The final test confusion matrix shows how the model
classified the 1,000 test claims.
""")

confusion_data = {
    "Actual Not Denied": [340, 445],
    "Actual Denied": [54, 161]
}

import pandas as pd

confusion_df = pd.DataFrame(
    confusion_data,
    index=["Predicted Not Denied", "Predicted Denied"]
)

st.dataframe(
    confusion_df,
    use_container_width=True
)

st.caption("""
Rows represent predicted classes. Columns represent actual classes.
""")

st.divider()

# ============================================================
# 6. BUSINESS INTERPRETATION
# ============================================================

st.header("Business Interpretation")

st.markdown("""
**What the results tell us:**

- The model identifies approximately 75% of actual denied claims.
- Precision is relatively low, indicating many false-positive flags.
- The model requires further improvement before it could support
  operational decisions.
- Predictions should be treated as exploratory risk indicators,
  not actual insurance decisions.
""")

st.warning("""
Important limitations:

1. The dataset is synthetically generated.
2. Model performance is modest.
3. False positives are relatively high.
4. The model is not validated for real-world insurance claims.
5. Human review would be necessary in any future decision-support use.
""")

st.caption(
    "Model evaluation results are from the project's final test evaluation."
)
