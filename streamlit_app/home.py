
import streamlit as st

st.title("Healthcare Claims Analytics")

st.markdown("""
An interactive healthcare claims analytics and
machine learning application.
""")

st.divider()

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Dataset Size", "5,000 Claims")
col2.metric("Prediction Model", "Logistic Regression")
col3.metric("Model Recall", "74.88%")

st.divider()

st.subheader("Application Features")

st.markdown("""
- **Claim Prediction:** Predict potential claim denial risk.
- **Prediction Results:** Review submitted predictions.
- **Model Insights:** Understand model performance and limitations.
- **Claims Data Explorer:** Explore claims using interactive filters.
""")
