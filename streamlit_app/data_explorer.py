
import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, URL

# ============================================================
# 1. PAGE TITLE
# ============================================================

st.title("Claims Data Explorer")

st.markdown("""
Explore healthcare claims using interactive filters,
summary metrics, and detailed claim records.
""")

st.divider()

# ============================================================
# 2. SECURE DATABASE CONNECTION
# ============================================================

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg2",
    username=st.secrets["database"]["user"],
    password=st.secrets["database"]["password"],
    host=st.secrets["database"]["host"],
    port=int(st.secrets["database"]["port"]),
    database=st.secrets["database"]["database"]
)

# ============================================================
# 3. LOAD CLAIMS DATA FROM POSTGRESQL
# ============================================================

@st.cache_data
def load_claims():

    engine = create_engine(DATABASE_URL)

    query = """
        SELECT
            c.*,
            m.insurance_plan
        FROM claims_ml.claims AS c
        LEFT JOIN claims_ml.members AS m
            ON c.member_id = m.member_id;
    """

    try:
        df = pd.read_sql(query, engine)
    finally:
        engine.dispose()

    df["claim_date"] = pd.to_datetime(df["claim_date"])

    return df


# ============================================================
# 4. MAIN DATA EXPLORER
# ============================================================

try:

    claims_df = load_claims()

    st.success("Claims data loaded successfully!")

    st.write(f"Total records available: **{len(claims_df):,}**")

    st.divider()

    # --------------------------------------------------------
    # 5. INSURANCE PLAN FILTER
    # --------------------------------------------------------

    st.subheader("Filter Claims")

    col1, col2 = st.columns(2)

    with col1:

        insurance_plans = ["All"] + sorted(
            claims_df["insurance_plan"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_plan = st.selectbox(
            "Select Insurance Plan",
            insurance_plans
        )

    filtered_df = claims_df.copy()

    if selected_plan != "All":

        filtered_df = filtered_df[
            filtered_df["insurance_plan"] == selected_plan
        ]

    # --------------------------------------------------------
    # 6. CLAIM STATUS FILTER
    # --------------------------------------------------------

    with col2:

        claim_statuses = ["All"] + sorted(
            filtered_df["claim_status"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_status = st.selectbox(
            "Select Claim Status",
            claim_statuses
        )

    if selected_status != "All":

        filtered_df = filtered_df[
            filtered_df["claim_status"] == selected_status
        ]

    # --------------------------------------------------------
    # 7. CLAIM DATE FILTER
    # --------------------------------------------------------

    st.subheader("Filter by Claim Date")

    min_date = claims_df["claim_date"].min().date()
    max_date = claims_df["claim_date"].max().date()

    date_range = st.date_input(
        "Select Claim Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(date_range) == 2:

        start_date, end_date = date_range

        if start_date > end_date:
            st.warning("Start date cannot be later than end date.")

        else:
            filtered_df = filtered_df[
                (filtered_df["claim_date"].dt.date >= start_date) &
                (filtered_df["claim_date"].dt.date <= end_date)
            ]

    st.write(
        f"Claims after applying all filters: **{len(filtered_df):,}**"
    )

    st.divider()

    # --------------------------------------------------------
    # 8. CLAIMS SUMMARY KPI CARDS
    # --------------------------------------------------------

    st.subheader("Claims Summary")

    total_claims = len(filtered_df)

    total_billed = filtered_df["billed_amount"].sum()

    total_paid = filtered_df["paid_amount"].sum()

    denied_count = (
        filtered_df["claim_status"] == "Denied"
    ).sum()

    denial_rate = (
        denied_count / total_claims * 100
        if total_claims > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Claims",
        f"{total_claims:,}"
    )

    col2.metric(
        "Total Billed Amount",
        f"${total_billed:,.2f}"
    )

    col3.metric(
        "Total Paid Amount",
        f"${total_paid:,.2f}"
    )

    col4.metric(
        "Denial Rate",
        f"{denial_rate:.2f}%"
    )

    st.divider()

# ============================================================
# 10. CLAIMS VISUALIZATION
# ============================================================

    st.subheader("Claims Analysis")


    st.divider()

    st.markdown("**Monthly Claims Trend**")

    monthly_claims = (
        filtered_df
        .assign(
            claim_month=filtered_df["claim_date"].dt.to_period("M").astype(str)
        )
        .groupby("claim_month")
        .size()
        .reset_index(name="total_claims")
        .set_index("claim_month")
    )

    st.line_chart(monthly_claims)

    st.divider()

    st.markdown("**Claims by Provider**")

    provider_claims = (
        filtered_df
        .groupby("provider_id")
        .size()
        .sort_values(ascending=False)
    )

    st.bar_chart(provider_claims)

    st.divider()

    st.markdown("**Provider Financial Analysis**")

    provider_financials = (
        filtered_df
        .groupby("provider_id")[["billed_amount", "paid_amount"]]
        .sum()
    )

    st.bar_chart(provider_financials)    


    if not filtered_df.empty:

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Claims by Status**")

            status_counts = (
                filtered_df["claim_status"]
                .value_counts()
            )

            st.bar_chart(status_counts)

        with col2:
            st.markdown("**Billed Amount by Insurance Plan**")

            plan_billing = (
                filtered_df.groupby("insurance_plan")["billed_amount"]
                .sum()
            )

            st.bar_chart(plan_billing)

    # --------------------------------------------------------
    # 9. FILTERED CLAIMS TABLE
    # --------------------------------------------------------

    st.subheader("Claims Details")

    if filtered_df.empty:

        st.info("No claims match the selected filters.")

    else:

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Export Claims Data")

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Claims (CSV)",
        data=csv_data,
        file_name="healthcare_claims_filtered.csv",
        mime="text/csv"
    )

except Exception as e:

    st.error(
        f"Unable to load or display claims data: {e}"
    )
