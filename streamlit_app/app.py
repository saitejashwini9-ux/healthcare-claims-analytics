
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Healthcare Claims Analytics",
    page_icon="🏥",
    layout="wide"
)

# ============================================================
# 2. APPLICATION NAVIGATION
# ============================================================

home_page = st.Page(
    "home.py",
    title="Home",
    icon="🏠",
    default=True
)

prediction_page = st.Page(
    "prediction.py",
    title="Claim Prediction",
    icon="🔍"
)

results_page = st.Page(
    "results.py",
    title="Prediction Results",
    icon="📊"
)

model_insights_page = st.Page(
    "model_insights.py",
    title="Model Insights",
    icon="🧠"
)

data_explorer_page = st.Page(
    "data_explorer.py",
    title="Claims Data Explorer",
    icon="📁"
)

navigation = st.navigation(
    [
        home_page,
        prediction_page,
        results_page,
        model_insights_page,
        data_explorer_page
    ],
    position="sidebar"
)

# ============================================================
# 3. SIDEBAR FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Healthcare Claims Analytics"
)

st.sidebar.caption(
    "Exploratory ML Application | Synthetic Data"
)

# ============================================================
# 4. RUN SELECTED PAGE
# ============================================================

navigation.run()
