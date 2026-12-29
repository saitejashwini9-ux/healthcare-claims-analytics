
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

np.random.seed(42)

NUM_CLAIMS = 5000
NUM_MEMBERS = 1000

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "generated"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Healthcare Claims Synthetic Data Generator")
print("-------------------------------------------")
print(f"Target claims: {NUM_CLAIMS}")
print(f"Target members: {NUM_MEMBERS}")


# ============================================================
# 2. BUSINESS REFERENCE CATEGORIES
# ============================================================

INSURANCE_PLANS = ["Basic", "Standard", "Premium"]

REGIONS = ["North", "South", "East", "West", "Central"]

CLAIM_STATUSES = [
    "Approved",
    "Denied",
    "Pending",
    "Partially Paid"
]


# ============================================================
# 3. DIAGNOSIS REFERENCE DATA
# ============================================================

DIAGNOSES = {
    "Heart Disease": "Cardiovascular",
    "Hypertension": "Cardiovascular",
    "Migraine": "Neurological",
    "Arthritis": "Musculoskeletal",
    "Lower Back Pain": "Musculoskeletal",
    "Skin Infection": "Dermatological",
    "Type 2 Diabetes": "Endocrine",
    "Asthma": "Respiratory",
    "Common Cold": "Respiratory",
    "Thyroid Disorder": "Endocrine"
}

diagnoses_df = pd.DataFrame([
    {
        "diagnosis_id": 301 + i,
        "diagnosis_code": f"D{i + 1:03d}",
        "diagnosis_description": diagnosis,
        "diagnosis_category": category
    }
    for i, (diagnosis, category) in enumerate(DIAGNOSES.items())
])


# ============================================================
# 4. PROCEDURE REFERENCE DATA
# ============================================================

PROCEDURES = {
    "ECG Test": "Diagnostic",
    "Chest X-Ray": "Diagnostic",
    "CBC": "Laboratory",
    "Blood Glucose": "Laboratory",
    "Joint Injection": "Treatment",
    "Physical Therapy": "Treatment",
    "Neurological Assessment": "Consultation",
    "General Consultation": "Consultation"
}

procedures_df = pd.DataFrame([
    {
        "procedure_id": 401 + i,
        "procedure_code": f"P{i + 1:03d}",
        "procedure_description": procedure,
        "procedure_category": category
    }
    for i, (procedure, category) in enumerate(PROCEDURES.items())
])


# ============================================================
# 5. HEALTHCARE PROVIDER REFERENCE DATA
# ============================================================

PROVIDERS = [
    {
        "provider_id": 201,
        "provider_name": "National Medical Center",
        "specialty": "Cardiology",
        "region": "North"
    },
    {
        "provider_id": 202,
        "provider_name": "Green Valley Medical Center",
        "specialty": "Cardiology",
        "region": "South"
    },
    {
        "provider_id": 203,
        "provider_name": "CarePlus Hospital",
        "specialty": "Neurology",
        "region": "East"
    },
    {
        "provider_id": 204,
        "provider_name": "Sunrise Healthcare",
        "specialty": "Orthopedics",
        "region": "West"
    },
    {
        "provider_id": 205,
        "provider_name": "Community Health Hospital",
        "specialty": "Orthopedics",
        "region": "Central"
    },
    {
        "provider_id": 206,
        "provider_name": "City General Hospital",
        "specialty": "General Medicine",
        "region": "North"
    },
    {
        "provider_id": 207,
        "provider_name": "Metro Health Clinic",
        "specialty": "General Medicine",
        "region": "South"
    },
    {
        "provider_id": 208,
        "provider_name": "Wellness Specialty Clinic",
        "specialty": "Dermatology",
        "region": "East"
    }
]

providers_df = pd.DataFrame(PROVIDERS)


# ============================================================
# 6. GENERATE SYNTHETIC MEMBERS
# ============================================================

members_df = pd.DataFrame({
    "member_id": np.arange(10001, 10001 + NUM_MEMBERS),

    "age": np.random.randint(
        18,
        91,
        NUM_MEMBERS
    ),

    "gender": np.random.choice(
        ["Male", "Female"],
        NUM_MEMBERS
    ),

    "region": np.random.choice(
        REGIONS,
        NUM_MEMBERS
    ),

    "insurance_plan": np.random.choice(
        INSURANCE_PLANS,
        NUM_MEMBERS,
        p=[0.30, 0.45, 0.25]
    )
})


# ============================================================
# 7. DEFINE PROCEDURE AND DIAGNOSIS COST FACTORS
# ============================================================

PROCEDURE_BASE_COST = {
    "ECG Test": 800,
    "Chest X-Ray": 450,
    "CBC": 250,
    "Blood Glucose": 150,
    "Joint Injection": 1200,
    "Physical Therapy": 500,
    "Neurological Assessment": 1600,
    "General Consultation": 300
}

DIAGNOSIS_COST_FACTOR = {
    "Heart Disease": 1.40,
    "Hypertension": 1.15,
    "Migraine": 1.25,
    "Arthritis": 1.10,
    "Lower Back Pain": 1.05,
    "Skin Infection": 0.95,
    "Type 2 Diabetes": 1.10,
    "Asthma": 1.00,
    "Common Cold": 0.75,
    "Thyroid Disorder": 0.90
}

PLAN_ALLOWED_FACTOR = {
    "Basic": (0.75, 0.90),
    "Standard": (0.70, 0.88),
    "Premium": (0.80, 0.95)
}


# ============================================================
# 8. GENERATE 5,000 SYNTHETIC CLAIMS
# ============================================================

claims_df = pd.DataFrame({
    "claim_id": np.arange(
        100001,
        100001 + NUM_CLAIMS
    ),

    "member_id": np.random.choice(
        members_df["member_id"],
        NUM_CLAIMS
    ),

    "provider_id": np.random.choice(
        providers_df["provider_id"],
        NUM_CLAIMS
    ),

    "diagnosis_id": np.random.choice(
        diagnoses_df["diagnosis_id"],
        NUM_CLAIMS
    ),

    "procedure_id": np.random.choice(
        procedures_df["procedure_id"],
        NUM_CLAIMS
    ),

    "claim_date": pd.to_datetime(
        np.random.choice(
            pd.date_range(
                start="2025-01-01",
                end="2026-12-31"
            ),
            NUM_CLAIMS
        )
    )
})


# ============================================================
# 9. CONNECT CLAIMS WITH MEMBER AND REFERENCE DATA
# ============================================================

diagnosis_lookup = diagnoses_df.set_index(
    "diagnosis_id"
)["diagnosis_description"]

diagnosis_category_lookup = diagnoses_df.set_index(
    "diagnosis_id"
)["diagnosis_category"]

procedure_lookup = procedures_df.set_index(
    "procedure_id"
)["procedure_description"]

member_plan_lookup = members_df.set_index(
    "member_id"
)["insurance_plan"]

member_age_lookup = members_df.set_index(
    "member_id"
)["age"]

claims_df["diagnosis_description"] = (
    claims_df["diagnosis_id"].map(diagnosis_lookup)
)

claims_df["diagnosis_category"] = (
    claims_df["diagnosis_id"].map(
        diagnosis_category_lookup
    )
)

claims_df["procedure_description"] = (
    claims_df["procedure_id"].map(procedure_lookup)
)

claims_df["insurance_plan"] = (
    claims_df["member_id"].map(member_plan_lookup)
)

claims_df["age"] = (
    claims_df["member_id"].map(member_age_lookup)
)


# ============================================================
# 10. CALCULATE BILLED AMOUNTS
# ============================================================

base_cost = claims_df["procedure_description"].map(
    PROCEDURE_BASE_COST
)

diagnosis_factor = claims_df["diagnosis_description"].map(
    DIAGNOSIS_COST_FACTOR
)

random_variation = np.random.uniform(
    0.80,
    1.20,
    NUM_CLAIMS
)

claims_df["billed_amount"] = (
    base_cost
    * diagnosis_factor
    * random_variation
).round(2)


# ============================================================
# 11. CALCULATE ALLOWED AMOUNTS
# ============================================================

allowed_factors = np.array([
    np.random.uniform(
        *PLAN_ALLOWED_FACTOR[plan]
    )
    for plan in claims_df["insurance_plan"]
])

claims_df["allowed_amount"] = (
    claims_df["billed_amount"]
    * allowed_factors
).round(2)


# ============================================================
# 12. GENERATE CLAIM DENIAL PROBABILITIES
# ============================================================

# Important:
# Denial probability is based on features available
# at claim submission time.
#
# We do NOT use allowed_amount or paid_amount to
# determine the denial outcome.

denial_score = np.full(
    NUM_CLAIMS,
    -1.75
)

# Insurance plan risk factors
denial_score += np.where(
    claims_df["insurance_plan"] == "Basic",
    0.35,
    0
)

denial_score += np.where(
    claims_df["insurance_plan"] == "Standard",
    0.10,
    0
)

denial_score += np.where(
    claims_df["insurance_plan"] == "Premium",
    -0.25,
    0
)

# Diagnosis category risk factors
denial_score += np.where(
    claims_df["diagnosis_category"] == "Cardiovascular",
    0.35,
    0
)

denial_score += np.where(
    claims_df["diagnosis_category"] == "Musculoskeletal",
    0.20,
    0
)

denial_score += np.where(
    claims_df["diagnosis_category"] == "Neurological",
    0.15,
    0
)

# Procedure risk factors
denial_score += np.where(
    claims_df["procedure_description"] == "Joint Injection",
    0.30,
    0
)

denial_score += np.where(
    claims_df["procedure_description"] == "Neurological Assessment",
    0.20,
    0
)

# Provider risk factors
provider_risk = {
    201: 0.25,
    202: 0.10,
    203: 0.15,
    204: 0.05,
    205: 0.10,
    206: -0.10,
    207: -0.05,
    208: 0.15
}

denial_score += (
    claims_df["provider_id"]
    .map(provider_risk)
    .to_numpy()
)

# Billed amount risk factor
# Higher billed amounts receive a modestly higher risk score.

billed_amount_zscore = (
    claims_df["billed_amount"]
    - claims_df["billed_amount"].mean()
) / claims_df["billed_amount"].std()

denial_score += (
    0.25 * billed_amount_zscore.to_numpy()
)

# Age risk factor
denial_score += np.where(
    claims_df["age"] >= 65,
    0.15,
    0
)

denial_score += np.where(
    claims_df["age"] < 25,
    0.05,
    0
)


# Convert risk score into probability using sigmoid.
denial_probability = (
    1 / (1 + np.exp(-denial_score))
)

# Keep probabilities within reasonable bounds.
denial_probability = np.clip(
    denial_probability,
    0.05,
    0.50
)


# ============================================================
# 13. GENERATE CLAIM STATUSES
# ============================================================

random_values = np.random.random(
    NUM_CLAIMS
)

# First, identify denied claims.
denied_mask = (
    random_values < denial_probability
)

claims_df["claim_status"] = "Approved"

claims_df.loc[
    denied_mask,
    "claim_status"
] = "Denied"

# Assign remaining statuses among non-denied claims.
non_denied_mask = ~denied_mask

remaining_random_values = np.random.random(
    non_denied_mask.sum()
)

claims_df.loc[
    non_denied_mask,
    "claim_status"
] = np.select(
    [
        remaining_random_values < 0.73,
        remaining_random_values < 0.88
    ],
    [
        "Approved",
        "Pending"
    ],
    default="Partially Paid"
)


# ============================================================
# 14. CALCULATE INSURANCE PAID AMOUNTS
# ============================================================

paid_factors = np.zeros(NUM_CLAIMS)

approved_mask = (
    claims_df["claim_status"] == "Approved"
)

partial_mask = (
    claims_df["claim_status"] == "Partially Paid"
)

paid_factors[approved_mask] = np.random.uniform(
    0.80,
    1.00,
    approved_mask.sum()
)

paid_factors[partial_mask] = np.random.uniform(
    0.20,
    0.70,
    partial_mask.sum()
)

claims_df["paid_amount"] = (
    claims_df["allowed_amount"]
    * paid_factors
).round(2)


# ============================================================
# 15. REMOVE HELPER COLUMNS
# ============================================================

claims_df = claims_df.drop(
    columns=[
        "diagnosis_description",
        "diagnosis_category",
        "procedure_description",
        "insurance_plan",
        "age"
    ]
)


# ============================================================
# 16. DATA QUALITY VALIDATION
# ============================================================

assert len(members_df) == NUM_MEMBERS
assert len(claims_df) == NUM_CLAIMS

assert claims_df["claim_id"].is_unique
assert members_df["member_id"].is_unique

assert claims_df["member_id"].isin(
    members_df["member_id"]
).all()

assert claims_df["provider_id"].isin(
    providers_df["provider_id"]
).all()

assert claims_df["diagnosis_id"].isin(
    diagnoses_df["diagnosis_id"]
).all()

assert claims_df["procedure_id"].isin(
    procedures_df["procedure_id"]
).all()

assert (
    claims_df["allowed_amount"]
    <= claims_df["billed_amount"]
).all()

assert (
    claims_df["paid_amount"]
    <= claims_df["allowed_amount"]
).all()

assert (
    claims_df["paid_amount"] >= 0
).all()

assert not claims_df.isnull().any().any()

assert claims_df["claim_status"].isin(
    CLAIM_STATUSES
).all()

print("\nData Quality Validation")
print("-----------------------")
print("All primary keys are unique.")
print("All foreign key references are valid.")
print("Allowed amounts do not exceed billed amounts.")
print("Paid amounts do not exceed allowed amounts.")
print("All claim statuses are valid.")
print("No missing values found in claims.")


# ============================================================
# 17. EXPORT DATASETS TO CSV
# ============================================================

members_df.to_csv(
    OUTPUT_DIR / "members.csv",
    index=False
)

providers_df.to_csv(
    OUTPUT_DIR / "providers.csv",
    index=False
)

diagnoses_df.to_csv(
    OUTPUT_DIR / "diagnoses.csv",
    index=False
)

procedures_df.to_csv(
    OUTPUT_DIR / "procedures.csv",
    index=False
)

claims_df.to_csv(
    OUTPUT_DIR / "claims.csv",
    index=False
)


# ============================================================
# 18. DISPLAY FINAL SUMMARY
# ============================================================

print("\nSynthetic Data Generation Completed")
print("------------------------------------")

print(f"Members generated: {len(members_df)}")
print(f"Providers generated: {len(providers_df)}")
print(f"Diagnoses generated: {len(diagnoses_df)}")
print(f"Procedures generated: {len(procedures_df)}")
print(f"Claims generated: {len(claims_df)}")

print("\nClaim Status Distribution:")
print(
    claims_df["claim_status"]
    .value_counts()
)

print("\nClaim Status Percentages:")
print(
    (
        claims_df["claim_status"]
        .value_counts(normalize=True) * 100
    ).round(2)
)

print("\nAverage Denial Probability:")
print(
    round(
        denial_probability.mean() * 100,
        2
    ),
    "%"
)

print("\nFinancial Summary:")
print(
    claims_df[
        [
            "billed_amount",
            "allowed_amount",
            "paid_amount"
        ]
    ].sum().round(2)
)

print("\nGenerated files saved in:")
print(OUTPUT_DIR)

print("\nCLAIMS DATA PREVIEW")
print("-------------------")
print(claims_df.head())

print("\nCLAIMS DATA STRUCTURE")
print("---------------------")
claims_df.info()

print("\nCLAIMS DATA SHAPE")
print("-----------------")
print(claims_df.shape)

print("\nMISSING VALUES")
print("--------------")
print(claims_df.isnull().sum())

print("\nDENIAL RATE BY INSURANCE PLAN")
print("-----------------------------")
print(
    claims_df.merge(
        members_df[
            ["member_id", "insurance_plan"]
        ],
        on="member_id",
        how="left"
    )
    .groupby("insurance_plan")["claim_status"]
    .apply(
        lambda x: (x == "Denied").mean() * 100
    )
    .round(2)
)

print("\nDENIAL RATE BY PROVIDER")
print("-----------------------")
print(
    claims_df.groupby("provider_id")["claim_status"]
    .apply(
        lambda x: (x == "Denied").mean() * 100
    )
    .round(2)
)

print("\nCLAIMS DATA GENERATION COMPLETED SUCCESSFULLY")
