import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from db_config import engine

# Retrieve claims data from PostgreSQL
query = "SELECT * FROM claims"

claims_df = pd.read_sql(query, engine)

# Convert claim_date to datetime
claims_df["claim_date"] = pd.to_datetime(claims_df["claim_date"])

print("\nUpdated Data Types:")
print(claims_df.dtypes)

print("\nHealthcare Claims Data")
print("----------------------")
print(claims_df.head())

print("\nTotal records:", len(claims_df))
print("Total columns:", len(claims_df.columns))

print("\nDataset Information")
print("-------------------")

print(claims_df.info())

print("\nColumn Names:")
print(claims_df.columns.tolist())

print("\nData Types:")
print(claims_df.dtypes)

print("\nMissing Value Analysis")
print("----------------------")

print(claims_df.isnull().sum())

print("\nTotal Missing Values:")
print(claims_df.isnull().sum().sum())

print("\nDuplicate Record Analysis")
print("-------------------------")

print("Duplicate rows:", claims_df.duplicated().sum())

print("Duplicate Claim IDs:", claims_df["claim_id"].duplicated().sum())

print("\nFinancial Data Validation")
print("-------------------------")

print(
    "Negative billed amounts:",
    (claims_df["billed_amount"] < 0).sum()
)

print(
    "Negative allowed amounts:",
    (claims_df["allowed_amount"] < 0).sum()
)

print(
    "Negative paid amounts:",
    (claims_df["paid_amount"] < 0).sum()
)

print(
    "Allowed amount greater than billed:",
    (claims_df["allowed_amount"] > claims_df["billed_amount"]).sum()
)

print(
    "Paid amount greater than allowed:",
    (claims_df["paid_amount"] > claims_df["allowed_amount"]).sum()
)


print("\nDescriptive Statistics")
print("----------------------")

print(
    claims_df[
        ["billed_amount", "allowed_amount", "paid_amount"]
    ].describe()
)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))

sns.histplot(
    data=claims_df,
    x="billed_amount",
    bins=8,
    kde=True
)

plt.title("Distribution of Healthcare Claim Billed Amounts")
plt.xlabel("Billed Amount ($)")
plt.ylabel("Number of Claims")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

claims_df[
    ["billed_amount", "allowed_amount", "paid_amount"]
].plot(kind="box")

plt.title("Distribution of Healthcare Claim Amounts")
plt.ylabel("Amount ($)")
plt.xlabel("Financial Measure")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.countplot(
    data=claims_df,
    x="claim_status",
    hue="claim_status",
    order=claims_df["claim_status"].value_counts().index,
    palette="Set2",
    legend=False
)

plt.title("Healthcare Claims by Status")
plt.xlabel("Claim Status")
plt.ylabel("Number of Claims")
plt.xticks(rotation=15)

plt.tight_layout()
plt.show()

print("\nClaim Status Analysis")
print("---------------------")

status_summary = (
    claims_df["claim_status"]
    .value_counts()
    .reset_index()
)

status_summary.columns = ["Claim Status", "Claim Count"]

status_summary["Percentage"] = (
    status_summary["Claim Count"]
    / len(claims_df) * 100
)

print(status_summary)


# Extract month from claim date
claims_df["month"] = claims_df["claim_date"].dt.to_period("M")

# Monthly financial summary
monthly_summary = (
    claims_df.groupby("month")
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_allowed=("allowed_amount", "sum"),
        total_paid=("paid_amount", "sum")
    )
    .reset_index()
    
)
monthly_summary = monthly_summary.sort_values("month")

monthly_summary["month"] = (
    monthly_summary["month"].astype(str)
)

print("\nMonthly Claims Analysis")
print("----------------------")
print(monthly_summary)

plt.figure(figsize=(10, 6))

plt.plot(
    monthly_summary["month"],
    monthly_summary["total_billed"],
    marker="o",
    label="Billed Amount"
)

plt.plot(
    monthly_summary["month"],
    monthly_summary["total_allowed"],
    marker="o",
    label="Allowed Amount"
)

plt.plot(
    monthly_summary["month"],
    monthly_summary["total_paid"],
    marker="o",
    label="Paid Amount"
)

plt.title("Monthly Healthcare Claims Financial Trends")
plt.xlabel("Month")
plt.ylabel("Amount ($)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# Filter April claims
april_claims = claims_df[
    claims_df["claim_date"].dt.month == 4
]

print("\nApril Claims Investigation")
print("--------------------------")

print(
    april_claims[
        [
            "claim_id",
            "billed_amount",
            "allowed_amount",
            "paid_amount",
            "claim_status"
        ]
    ].to_string(index=False)
)

print("\nApril Payment Summary by Status")

print(
    april_claims.groupby("claim_status")
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_paid=("paid_amount", "sum")
    )
)

# Load provider information
providers_df = pd.read_sql(
    "SELECT provider_id, provider_name, specialty, region FROM providers",
    engine
)

# Join claims with providers
provider_claims = claims_df.merge(
    providers_df,
    on="provider_id",
    how="left"
)

# Provider financial analysis
provider_summary = (
    provider_claims.groupby(
        ["provider_name", "specialty"]
    )
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_allowed=("allowed_amount", "sum"),
        total_paid=("paid_amount", "sum")
    )
    .reset_index()
    .sort_values("total_billed", ascending=False)
)

print("\nProvider Performance Analysis")
print("-----------------------------")
print(provider_summary.to_string(index=False))

provider_plot = provider_summary.set_index("provider_name")[
    ["total_billed", "total_allowed", "total_paid"]
]

provider_plot.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

plt.title("Provider Financial Performance")
plt.xlabel("Healthcare Provider")
plt.ylabel("Amount ($)")
plt.xticks(rotation=40, ha="right")
plt.legend(
    ["Billed Amount", "Allowed Amount", "Paid Amount"]
)

plt.tight_layout()
plt.show()

# Specialty-level financial analysis

specialty_summary = (
    provider_claims.groupby("specialty")
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_allowed=("allowed_amount", "sum"),
        total_paid=("paid_amount", "sum"),
        average_billed=("billed_amount", "mean")
    )
    .reset_index()
    .sort_values("total_billed", ascending=False)
)

print("\nSpecialty Performance Analysis")
print("------------------------------")
print(specialty_summary.to_string(index=False))

# Specialty financial performance chart

specialty_plot = specialty_summary.set_index("specialty")[
    ["total_billed", "total_allowed", "total_paid"]
]

specialty_plot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

plt.title("Healthcare Specialty Financial Performance")
plt.xlabel("Medical Specialty")
plt.ylabel("Amount ($)")
plt.xticks(rotation=30, ha="right")
plt.legend(
    ["Billed Amount", "Allowed Amount", "Paid Amount"]
)

plt.tight_layout()
plt.show()

# Specialty financial performance chart

specialty_plot = specialty_summary.set_index("specialty")[
    ["total_billed", "total_allowed", "total_paid"]
]

specialty_plot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

plt.title("Specialty Financial Performance")
plt.xlabel("Medical Specialty")
plt.ylabel("Amount ($)")
plt.xticks(rotation=30, ha="right")
plt.legend(
    ["Billed Amount", "Allowed Amount", "Paid Amount"]
)

plt.tight_layout()
plt.show()

# Calculate payment rate by specialty

specialty_summary["payment_rate"] = (
    specialty_summary["total_paid"]
    / specialty_summary["total_billed"]
) * 100

specialty_summary = specialty_summary.sort_values(
    "payment_rate",
    ascending=False
)

print("\nSpecialty Payment Rate Analysis")
print("--------------------------------")
print(
    specialty_summary[
        ["specialty", "total_billed", "total_paid", "payment_rate"]
    ].to_string(index=False)
)

# Specialty payment rate chart

plt.figure(figsize=(10, 6))

sns.barplot(
    data=specialty_summary,
    x="specialty",
    y="payment_rate"
)

plt.title("Payment Rate by Medical Specialty")
plt.xlabel("Medical Specialty")
plt.ylabel("Payment Rate (%)")
plt.xticks(rotation=30, ha="right")

plt.tight_layout()
plt.show()

# Load diagnosis reference data

diagnoses_df = pd.read_sql(
    """
    SELECT
        diagnosis_id,
        diagnosis_description,
        diagnosis_category
    FROM diagnoses
    """,
    engine
)

# Join claims with diagnosis information

diagnosis_claims = claims_df.merge(
    diagnoses_df,
    on="diagnosis_id",
    how="left"
)

# Analyze financial performance by diagnosis

diagnosis_summary = (
    diagnosis_claims.groupby(
        ["diagnosis_description", "diagnosis_category"]
    )
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_allowed=("allowed_amount", "sum"),
        total_paid=("paid_amount", "sum"),
        average_billed=("billed_amount", "mean")
    )
    .reset_index()
    .sort_values("total_billed", ascending=False)
)

print("\nDiagnosis Performance Analysis")
print("--------------------------------")
print(diagnosis_summary.to_string(index=False))

# Top 10 diagnoses by total billed amount

diagnosis_plot = diagnosis_summary.sort_values(
    "total_billed",
    ascending=False
).head(10)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=diagnosis_plot,
    x="total_billed",
    y="diagnosis_description"
)

plt.title("Healthcare Expenditure by Diagnosis")
plt.xlabel("Total Billed Amount ($)")
plt.ylabel("Diagnosis")

plt.tight_layout()
plt.show()

# Diagnosis category-level financial analysis

category_summary = (
    diagnosis_claims.groupby("diagnosis_category")
    .agg(
        claim_count=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        total_allowed=("allowed_amount", "sum"),
        total_paid=("paid_amount", "sum"),
        average_billed=("billed_amount", "mean")
    )
    .reset_index()
    .sort_values("total_billed", ascending=False)
)

print("\nDiagnosis Category Performance")
print("--------------------------------")
print(category_summary.to_string(index=False))


# Diagnosis category financial comparison

category_plot = category_summary.set_index(
    "diagnosis_category"
)[
    ["total_billed", "total_allowed", "total_paid"]
]

category_plot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

plt.title("Financial Performance by Diagnosis Category")
plt.xlabel("Diagnosis Category")
plt.ylabel("Amount ($)")
plt.xticks(rotation=30, ha="right")

plt.legend(
    ["Billed Amount", "Allowed Amount", "Paid Amount"]
)

plt.tight_layout()
plt.show()


# Calculate payment rate by diagnosis category

category_summary["payment_rate"] = (
    category_summary["total_paid"]
    / category_summary["total_billed"]
) * 100

category_summary = category_summary.sort_values(
    "payment_rate",
    ascending=False
)

print("\nPayment Rate by Diagnosis Category")
print("------------------------------------")

print(
    category_summary[
        [
            "diagnosis_category",
            "total_billed",
            "total_paid",
            "payment_rate"
        ]
    ].to_string(index=False)
)

# Healthcare Claims Business KPI Summary

total_claims = len(claims_df)

total_billed = claims_df["billed_amount"].sum()
total_allowed = claims_df["allowed_amount"].sum()
total_paid = claims_df["paid_amount"].sum()

average_billed = claims_df["billed_amount"].mean()

overall_payment_rate = (
    total_paid / total_billed
) * 100

denied_claims = (
    claims_df["claim_status"] == "Denied"
).sum()

approved_claims = (
    claims_df["claim_status"] == "Approved"
).sum()

pending_claims = (
    claims_df["claim_status"] == "Pending"
).sum()

partially_paid_claims = (
    claims_df["claim_status"] == "Partially Paid"
).sum()

print("\nHealthcare Claims KPI Summary")
print("--------------------------------")

print(f"Total Claims: {total_claims}")
print(f"Total Billed: ${total_billed:,.2f}")
print(f"Total Allowed: ${total_allowed:,.2f}")
print(f"Total Paid: ${total_paid:,.2f}")
print(f"Average Billed per Claim: ${average_billed:,.2f}")
print(f"Overall Payment Rate: {overall_payment_rate:.2f}%")

print(f"Approved Claims: {approved_claims}")
print(f"Denied Claims: {denied_claims}")
print(f"Pending Claims: {pending_claims}")
print(f"Partially Paid Claims: {partially_paid_claims}")