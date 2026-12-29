
import pandas as pd
import numpy as np
import sys
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    roc_curve
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from db_config import engine

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("HEALTHCARE CLAIMS - FEATURE ENGINEERING")
print("----------------------------------------")


# ============================================================
# 2. LOAD CLAIMS AND MEMBER DATA
# ============================================================

query = """
SELECT
    c.claim_id,
    c.member_id,
    c.provider_id,
    c.diagnosis_id,
    c.procedure_id,
    c.claim_date,
    c.billed_amount,
    c.allowed_amount,
    c.claim_status,
    c.paid_amount,
    m.age,
    m.gender,
    m.region,
    m.insurance_plan

FROM claims_ml.claims c

JOIN claims_ml.members m
    ON c.member_id = m.member_id;
"""

df = pd.read_sql(query, engine)

print("\nDATA LOADING")
print("------------")
print("Rows:", len(df))
print("Columns:", len(df.columns))

assert len(df) == 5000
assert not df.isnull().any().any()


# ============================================================
# 3. DATE FEATURE ENGINEERING
# ============================================================

print("\nDATE FEATURE ENGINEERING")
print("------------------------")

df["claim_date"] = pd.to_datetime(
    df["claim_date"],
    errors="coerce"
)

assert df["claim_date"].notna().all()

df["claim_year"] = df["claim_date"].dt.year
df["claim_month"] = df["claim_date"].dt.month
df["claim_quarter"] = df["claim_date"].dt.quarter

print("\nCLAIM QUARTER DISTRIBUTION")
print(df["claim_quarter"].value_counts().sort_index())


# ============================================================
# 4. AGE AND FINANCIAL FEATURE ENGINEERING
# ============================================================

print("\nAGE FEATURE ENGINEERING")
print("-----------------------")

df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 17, 35, 50, 65, 120],
    labels=[
        "Under 18",
        "18-35",
        "36-50",
        "51-65",
        "Above 65"
    ]
)

print(df["age_group"].value_counts().sort_index())

print("\nFINANCIAL FEATURE ENGINEERING")
print("-----------------------------")

df["adjustment_amount"] = (
    df["billed_amount"] - df["allowed_amount"]
)

df["allowed_to_billed_ratio"] = (
    df["allowed_amount"] /
    df["billed_amount"].replace(0, np.nan)
)

df["allowed_to_billed_percentage"] = (
    df["allowed_to_billed_ratio"] * 100
)

print(
    df[
        [
            "billed_amount",
            "allowed_amount",
            "adjustment_amount",
            "allowed_to_billed_percentage"
        ]
    ].describe().round(2)
)


# ============================================================
# 5. TARGET VARIABLE
# ============================================================

print("\nTARGET VARIABLE")
print("---------------")

df["denial_target"] = (
    df["claim_status"] == "Denied"
).astype(int)

print("\nTARGET COUNTS")
print(df["denial_target"].value_counts())

print("\nTARGET PERCENTAGES")

print(
    (
        df["denial_target"].value_counts(normalize=True) * 100
    ).round(2)
)

print("\nSTATUS MAPPING")

print(
    df[["claim_status", "denial_target"]]
    .drop_duplicates()
    .sort_values("claim_status")
)


# ============================================================
# 6. SELECT PREDICTION FEATURES
# ============================================================

print("\nPREPARING MACHINE LEARNING DATASET")
print("----------------------------------")

# Only use information available at claim submission.
# Financial outcome columns are excluded to avoid leakage.

feature_columns = [
    "billed_amount",
    "age",
    "gender",
    "region",
    "insurance_plan",
    "claim_year",
    "claim_month",
    "provider_id",
    "diagnosis_id",
    "procedure_id"
]

X = df[feature_columns].copy()
y = df["denial_target"].copy()

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())


# ============================================================
# 7. TRAIN-TEST-VALIDATION SPLIT
# ============================================================

print("\nTRAIN-TEST-VALIDATION SPLIT")
print("---------------------------")

# First split:
# 80% training pool and 20% final test data.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split:
# 80% model training and 20% validation.

X_train_model, X_validation, y_train_model, y_validation = (
    train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )
)

print("Original dataset:", len(X))
print("Model training rows:", len(X_train_model))
print("Validation rows:", len(X_validation))
print("Final test rows:", len(X_test))

print("\nMODEL TRAINING TARGET DISTRIBUTION")
print(y_train_model.value_counts())

print("\nVALIDATION TARGET DISTRIBUTION")
print(y_validation.value_counts())

print("\nFINAL TEST TARGET DISTRIBUTION")
print(y_test.value_counts())


# ============================================================
# 8. IDENTIFY FEATURE TYPES
# ============================================================

numerical_features = [
    "billed_amount",
    "age",
    "claim_year",
    "claim_month"
]

categorical_features = [
    "gender",
    "region",
    "insurance_plan",
    "provider_id",
    "diagnosis_id",
    "procedure_id"
]

print("\nNUMERICAL FEATURES")
print(numerical_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)


# ============================================================
# 9. BUILD PREPROCESSING PIPELINE
# ============================================================

print("\nBUILDING PREPROCESSING PIPELINE")
print("--------------------------------")

numerical_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_transformer,
            numerical_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================================
# 10. FIT AND TRANSFORM DATA
# ============================================================

print("\nFITTING PREPROCESSOR")
print("--------------------")

# Fit ONLY on model training data.

X_train_processed = preprocessor.fit_transform(
    X_train_model
)

# Transform validation and test data using the same preprocessor.

X_validation_processed = preprocessor.transform(
    X_validation
)

X_test_processed = preprocessor.transform(
    X_test
)

print("Processed training shape:", X_train_processed.shape)
print("Processed validation shape:", X_validation_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

feature_names = preprocessor.get_feature_names_out()

print("\nTOTAL PROCESSED FEATURES:", len(feature_names))


# ============================================================
# 11. TRAIN BASELINE LOGISTIC REGRESSION
# ============================================================

print("\nTRAINING LOGISTIC REGRESSION")
print("----------------------------")

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(
    X_train_processed,
    y_train_model
)

y_test_pred = logistic_model.predict(
    X_test_processed
)

y_test_probability = logistic_model.predict_proba(
    X_test_processed
)[:, 1]

print("Baseline model training completed.")


# ============================================================
# 12. TRAIN CLASS-WEIGHTED LOGISTIC REGRESSION
# ============================================================

print("\nTRAINING BALANCED LOGISTIC REGRESSION")
print("-------------------------------------")

balanced_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

balanced_model.fit(
    X_train_processed,
    y_train_model
)

# Default threshold predictions on final test data.

y_test_balanced_pred = balanced_model.predict(
    X_test_processed
)

# Test probabilities.

y_test_balanced_probability = balanced_model.predict_proba(
    X_test_processed
)[:, 1]

# Validation probabilities for threshold selection.

y_validation_probability = balanced_model.predict_proba(
    X_validation_processed
)[:, 1]

print("Balanced model training completed.")


# ============================================================
# 13. MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    actual,
    predicted,
    probabilities
):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        actual,
        probabilities
    )

    print(f"\n{model_name}")
    print("-" * 45)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nCONFUSION MATRIX")

    print(
        confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Not Denied", "Denied"],
            zero_division=0
        )
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }


# ============================================================
# 14. EVALUATE BASELINE MODELS ON FINAL TEST DATA
# ============================================================

baseline_results = evaluate_model(
    "LOGISTIC REGRESSION",
    y_test,
    y_test_pred,
    y_test_probability
)

balanced_results = evaluate_model(
    "BALANCED LOGISTIC REGRESSION - DEFAULT 0.50",
    y_test,
    y_test_balanced_pred,
    y_test_balanced_probability
)


# ============================================================
# 15. INITIAL MODEL COMPARISON
# ============================================================

print("\nMODEL PERFORMANCE COMPARISON")
print("-----------------------------")

comparison_df = pd.DataFrame([
    baseline_results,
    balanced_results
])

print(
    comparison_df.round(4).to_string(index=False)
)


# ============================================================
# 16. VALIDATION-BASED THRESHOLD ANALYSIS
# ============================================================

print("\nVALIDATION-BASED THRESHOLD ANALYSIS")
print("-----------------------------------")

# Threshold selection uses validation data ONLY.

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]

threshold_results = []

for threshold in thresholds:

    threshold_predictions = (
        y_validation_probability >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_validation,
        threshold_predictions
    )

    precision = precision_score(
        y_validation,
        threshold_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        threshold_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        threshold_predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        threshold_predictions,
        labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "True Negatives": tn
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nVALIDATION THRESHOLD COMPARISON")
print("--------------------------------")

print(
    threshold_df.round(4).to_string(index=False)
)

# Select threshold using validation F1 score.

best_threshold_row = threshold_df.loc[
    threshold_df["F1 Score"].idxmax()
]

best_threshold = float(
    best_threshold_row["Threshold"]
)

print("\nSELECTED CLASSIFICATION THRESHOLD")
print("---------------------------------")

print("Best threshold:", best_threshold)

print(
    "Validation F1 Score:",
    round(best_threshold_row["F1 Score"], 4)
)

print(
    "Validation Precision:",
    round(best_threshold_row["Precision"], 4)
)

print(
    "Validation Recall:",
    round(best_threshold_row["Recall"], 4)
)

threshold_df.to_csv(
    MODEL_DIR / "validation_threshold_analysis.csv",
    index=False
)

joblib.dump(
    best_threshold,
    MODEL_DIR / "selected_classification_threshold.pkl"
)

print("\nValidation threshold analysis saved successfully.")


# ============================================================
# 17. FINAL BALANCED MODEL EVALUATION
# ============================================================

print("\nFINAL BALANCED MODEL EVALUATION")
print("--------------------------------")

# Apply the validation-selected threshold to the untouched test data.

y_test_final_pred = (
    y_test_balanced_probability >= best_threshold
).astype(int)

final_balanced_results = evaluate_model(
    "BALANCED LOGISTIC REGRESSION - SELECTED THRESHOLD",
    y_test,
    y_test_final_pred,
    y_test_balanced_probability
)

print("\nSELECTED THRESHOLD:", best_threshold)


# ============================================================
# 18. UPDATE MODEL COMPARISON
# ============================================================

comparison_df = pd.concat(
    [
        comparison_df,
        pd.DataFrame([final_balanced_results])
    ],
    ignore_index=True
)

print("\nUPDATED MODEL COMPARISON")
print("------------------------")

print(
    comparison_df.round(4).to_string(index=False)
)

comparison_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)


# ============================================================
# 19. LOGISTIC REGRESSION FEATURE IMPORTANCE
# ============================================================

print("\nFEATURE IMPORTANCE - LOGISTIC REGRESSION")
print("----------------------------------------")

coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": balanced_model.coef_[0]
})

coefficients["Absolute_Importance"] = (
    coefficients["Coefficient"].abs()
)

coefficients["Direction"] = np.where(
    coefficients["Coefficient"] > 0,
    "Higher predicted denial tendency",
    "Lower predicted denial tendency"
)

top_features = (
    coefficients
    .sort_values(
        by="Absolute_Importance",
        ascending=False
    )
    .head(15)
)

print("\nTOP 15 FEATURES")
print("---------------")

print(
    top_features[
        [
            "Feature",
            "Coefficient",
            "Direction"
        ]
    ].round(4).to_string(index=False)
)

coefficients.sort_values(
    by="Absolute_Importance",
    ascending=False
).to_csv(
    MODEL_DIR / "logistic_regression_feature_importance.csv",
    index=False
)

print("\nFeature importance results saved successfully.")


# ============================================================
# 20. BUSINESS-FRIENDLY FEATURE IMPORTANCE
# ============================================================

print("\nBUSINESS-FRIENDLY FEATURE IMPORTANCE")
print("------------------------------------")

procedure_lookup = pd.read_sql("""
    SELECT
        procedure_id::text AS id,
        procedure_description AS description
    FROM claims_ml.procedures
""", engine)

diagnosis_lookup = pd.read_sql("""
    SELECT
        diagnosis_id::text AS id,
        diagnosis_description AS description
    FROM claims_ml.diagnoses
""", engine)

provider_lookup = pd.read_sql("""
    SELECT
        provider_id::text AS id,
        provider_name AS description
    FROM claims_ml.providers
""", engine)

procedure_map = dict(zip(
    procedure_lookup["id"],
    procedure_lookup["description"]
))

diagnosis_map = dict(zip(
    diagnosis_lookup["id"],
    diagnosis_lookup["description"]
))

provider_map = dict(zip(
    provider_lookup["id"],
    provider_lookup["description"]
))


def translate_feature(feature):

    clean_feature = feature.replace("cat__", "")

    if clean_feature.startswith("procedure_id_"):
        identifier = clean_feature.replace(
            "procedure_id_", ""
        )
        return procedure_map.get(identifier, feature)

    elif clean_feature.startswith("diagnosis_id_"):
        identifier = clean_feature.replace(
            "diagnosis_id_", ""
        )
        return diagnosis_map.get(identifier, feature)

    elif clean_feature.startswith("provider_id_"):
        identifier = clean_feature.replace(
            "provider_id_", ""
        )
        return provider_map.get(identifier, feature)

    elif clean_feature.startswith("insurance_plan_"):
        return clean_feature.replace(
            "insurance_plan_",
            "Insurance Plan: "
        )

    elif clean_feature.startswith("gender_"):
        return clean_feature.replace(
            "gender_",
            "Gender: "
        )

    elif clean_feature.startswith("region_"):
        return clean_feature.replace(
            "region_",
            "Region: "
        )

    elif clean_feature.startswith("num__"):
        return clean_feature.replace(
            "num__",
            ""
        )

    return clean_feature


coefficients["Business_Feature"] = (
    coefficients["Feature"].apply(translate_feature)
)

business_importance = (
    coefficients
    .sort_values(
        by="Absolute_Importance",
        ascending=False
    )
    .head(15)
)

print("\nTOP 15 BUSINESS-FRIENDLY FEATURES")
print("--------------------------------")

print(
    business_importance[
        [
            "Business_Feature",
            "Coefficient",
            "Direction"
        ]
    ].round(4).to_string(index=False)
)

business_importance.to_csv(
    MODEL_DIR / "business_feature_importance.csv",
    index=False
)

print("\nBusiness-friendly feature report saved.")


# ============================================================
# 21. RANDOM FOREST MODEL
# ============================================================

print("\nTRAINING RANDOM FOREST MODEL")
print("----------------------------")

random_forest_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(
    X_train_processed,
    y_train_model
)

print("Random Forest training completed.")

rf_predictions = random_forest_model.predict(
    X_test_processed
)

rf_probabilities = random_forest_model.predict_proba(
    X_test_processed
)[:, 1]

rf_results = evaluate_model(
    "RANDOM FOREST",
    y_test,
    rf_predictions,
    rf_probabilities
)

comparison_df = pd.concat(
    [
        comparison_df,
        pd.DataFrame([rf_results])
    ],
    ignore_index=True
)

print("\nUPDATED MODEL COMPARISON")
print("------------------------")

print(
    comparison_df.round(4).to_string(index=False)
)

joblib.dump(
    random_forest_model,
    MODEL_DIR / "random_forest_model.pkl"
)

comparison_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print("\nRandom Forest model saved successfully.")


# ============================================================
# 22. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print("--------------------------------")

rf_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": random_forest_model.feature_importances_
})

rf_importance = rf_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 RANDOM FOREST FEATURES")
print("-----------------------------")

print(
    rf_importance.head(15).round(4).to_string(index=False)
)

rf_importance.to_csv(
    MODEL_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nRandom Forest feature importance saved.")


# ============================================================
# 23. PRECISION-RECALL CURVE ANALYSIS
# ============================================================

print("\nPRECISION-RECALL CURVE ANALYSIS")
print("--------------------------------")

balanced_probabilities = (
    y_test_balanced_probability
)

lr_precision, lr_recall, _ = precision_recall_curve(
    y_test,
    balanced_probabilities
)

rf_precision, rf_recall, _ = precision_recall_curve(
    y_test,
    rf_probabilities
)

lr_ap = average_precision_score(
    y_test,
    balanced_probabilities
)

rf_ap = average_precision_score(
    y_test,
    rf_probabilities
)

print(
    f"Balanced Logistic Regression AP: {lr_ap:.4f}"
)

print(
    f"Random Forest AP: {rf_ap:.4f}"
)

plt.figure(figsize=(9, 6))

plt.plot(
    lr_recall,
    lr_precision,
    label=f"Balanced Logistic Regression (AP={lr_ap:.3f})"
)

plt.plot(
    rf_recall,
    rf_precision,
    label=f"Random Forest (AP={rf_ap:.3f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Denied Claims")
plt.legend()
plt.grid(True)

plt.savefig(
    MODEL_DIR / "precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPrecision-recall curve saved successfully.")


# ============================================================
# 24. ROC CURVE COMPARISON
# ============================================================

print("\nROC CURVE ANALYSIS")
print("------------------")

lr_fpr, lr_tpr, _ = roc_curve(
    y_test,
    balanced_probabilities
)

rf_fpr, rf_tpr, _ = roc_curve(
    y_test,
    rf_probabilities
)

lr_roc_auc = roc_auc_score(
    y_test,
    balanced_probabilities
)

rf_roc_auc = roc_auc_score(
    y_test,
    rf_probabilities
)

print(
    f"Balanced Logistic Regression ROC-AUC: {lr_roc_auc:.4f}"
)

print(
    f"Random Forest ROC-AUC: {rf_roc_auc:.4f}"
)

plt.figure(figsize=(9, 6))

plt.plot(
    lr_fpr,
    lr_tpr,
    label=f"Balanced Logistic Regression (AUC={lr_roc_auc:.3f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC={rf_roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Denied Claims")

plt.legend()
plt.grid(True)

plt.savefig(
    MODEL_DIR / "roc_curve_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nROC curve saved successfully.")


# ============================================================
# 25. PREDICTION ERROR ANALYSIS
# ============================================================

print("\nPREDICTION ERROR ANALYSIS")
print("-------------------------")

error_analysis = X_test.copy()

error_analysis["actual_denial"] = y_test.values

error_analysis["predicted_probability"] = (
    balanced_probabilities
)

# Use the threshold selected on validation data.

error_analysis["predicted_denial"] = (
    balanced_probabilities >= best_threshold
).astype(int)

error_analysis["prediction_result"] = np.select(
    [
        (error_analysis["actual_denial"] == 1) &
        (error_analysis["predicted_denial"] == 1),

        (error_analysis["actual_denial"] == 0) &
        (error_analysis["predicted_denial"] == 0),

        (error_analysis["actual_denial"] == 0) &
        (error_analysis["predicted_denial"] == 1),

        (error_analysis["actual_denial"] == 1) &
        (error_analysis["predicted_denial"] == 0)
    ],
    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative"
    ],
    default="Unknown"
)

print("\nPREDICTION OUTCOME SUMMARY")
print("--------------------------")

print(
    error_analysis["prediction_result"]
    .value_counts()
    .to_string()
)

print("\nFALSE POSITIVE EXAMPLES")
print("-----------------------")

false_positives = error_analysis[
    error_analysis["prediction_result"] == "False Positive"
]

print(false_positives.head(5).to_string(index=False))

print("\nFALSE NEGATIVE EXAMPLES")
print("-----------------------")

false_negatives = error_analysis[
    error_analysis["prediction_result"] == "False Negative"
]

print(false_negatives.head(5).to_string(index=False))

error_analysis.to_csv(
    MODEL_DIR / "claim_prediction_error_analysis.csv",
    index=False
)

print("\nPrediction error analysis saved successfully.")


# ============================================================
# 26. PREDICTION ERROR ANALYSIS BY INSURANCE PLAN
# ============================================================

print("\nPREDICTION ERROR ANALYSIS BY INSURANCE PLAN")
print("-------------------------------------------")

plan_error_summary = pd.crosstab(
    error_analysis["insurance_plan"],
    error_analysis["prediction_result"]
)

print("\nERROR COUNTS BY INSURANCE PLAN")
print("------------------------------")

print(plan_error_summary.to_string())

plan_error_percentage = pd.crosstab(
    error_analysis["insurance_plan"],
    error_analysis["prediction_result"],
    normalize="index"
) * 100

print("\nERROR PERCENTAGES BY INSURANCE PLAN")
print("-----------------------------------")

print(plan_error_percentage.round(2).to_string())

plan_error_summary.to_csv(
    MODEL_DIR / "prediction_errors_by_insurance_plan.csv"
)

plan_error_percentage.to_csv(
    MODEL_DIR / "prediction_error_percentages_by_insurance_plan.csv"
)

print("\nInsurance plan error analysis saved successfully.")


# ============================================================
# 27. INSURANCE PLAN MODEL PERFORMANCE
# ============================================================

print("\nINSURANCE PLAN MODEL PERFORMANCE")
print("---------------------------------")

plan_metrics = []

for plan, group in error_analysis.groupby("insurance_plan"):

    actual = group["actual_denial"]
    predicted = group["predicted_denial"]

    tp = ((actual == 1) & (predicted == 1)).sum()
    tn = ((actual == 0) & (predicted == 0)).sum()
    fp = ((actual == 0) & (predicted == 1)).sum()
    fn = ((actual == 1) & (predicted == 0)).sum()

    precision = (
        tp / (tp + fp) if (tp + fp) > 0 else 0
    )

    recall = (
        tp / (tp + fn) if (tp + fn) > 0 else 0
    )

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    false_negative_rate = (
        fn / (fn + tp) if (fn + tp) > 0 else 0
    )

    plan_metrics.append({
        "Insurance_Plan": plan,
        "Total_Claims": len(group),
        "Precision": precision,
        "Denial_Recall": recall,
        "False_Positive_Rate": false_positive_rate,
        "False_Negative_Rate": false_negative_rate
    })

plan_metrics_df = pd.DataFrame(plan_metrics)

print("\nPLAN-LEVEL PERFORMANCE METRICS")
print("------------------------------")

print(
    plan_metrics_df.round(4).to_string(index=False)
)

plan_metrics_df.to_csv(
    MODEL_DIR / "insurance_plan_model_performance.csv",
    index=False
)

print("\nInsurance plan model performance saved successfully.")


# ============================================================
# 28. MODEL PERFORMANCE BY GENDER AND REGION
# ============================================================

print("\nMODEL PERFORMANCE BY GENDER AND REGION")
print("---------------------------------------")


def calculate_group_metrics(data, group_column):

    results = []

    for group_name, group in data.groupby(group_column):

        actual = group["actual_denial"]
        predicted = group["predicted_denial"]

        tp = ((actual == 1) & (predicted == 1)).sum()
        tn = ((actual == 0) & (predicted == 0)).sum()
        fp = ((actual == 0) & (predicted == 1)).sum()
        fn = ((actual == 1) & (predicted == 0)).sum()

        precision = (
            tp / (tp + fp) if (tp + fp) > 0 else 0
        )

        recall = (
            tp / (tp + fn) if (tp + fn) > 0 else 0
        )

        fpr = (
            fp / (fp + tn) if (fp + tn) > 0 else 0
        )

        fnr = (
            fn / (fn + tp) if (fn + tp) > 0 else 0
        )

        results.append({
            group_column: group_name,
            "Total_Claims": len(group),
            "Precision": precision,
            "Denial_Recall": recall,
            "False_Positive_Rate": fpr,
            "False_Negative_Rate": fnr
        })

    return pd.DataFrame(results)


# Performance by gender.

gender_metrics_df = calculate_group_metrics(
    error_analysis,
    "gender"
)

print("\nPERFORMANCE BY GENDER")
print("---------------------")

print(
    gender_metrics_df.round(4).to_string(index=False)
)


# Performance by region.

region_metrics_df = calculate_group_metrics(
    error_analysis,
    "region"
)

print("\nPERFORMANCE BY REGION")
print("---------------------")

print(
    region_metrics_df.round(4).to_string(index=False)
)


gender_metrics_df.to_csv(
    MODEL_DIR / "model_performance_by_gender.csv",
    index=False
)

region_metrics_df.to_csv(
    MODEL_DIR / "model_performance_by_region.csv",
    index=False
)

print("\nGender and regional performance reports saved successfully.")


# ============================================================
# 29. SAVE TRAINED MODELS AND PREPROCESSOR
# ============================================================

print("\nSAVING TRAINED MODELS")
print("---------------------")

joblib.dump(
    logistic_model,
    MODEL_DIR / "logistic_regression.pkl"
)

joblib.dump(
    balanced_model,
    MODEL_DIR / "balanced_logistic_regression.pkl"
)

joblib.dump(
    random_forest_model,
    MODEL_DIR / "random_forest_model.pkl"
)

joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.pkl"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl"
)

joblib.dump(
    best_threshold,
    MODEL_DIR / "selected_classification_threshold.pkl"
)

comparison_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print("Models and preprocessing pipeline saved.")
print("Selected threshold:", best_threshold)
print("Model directory:", MODEL_DIR)


# ============================================================
# 30. FINAL SUMMARY
# ============================================================

print("\nFINAL SUMMARY")
print("-------------")

print("Total dataset rows:", len(df))
print("Model training rows:", len(X_train_model))
print("Validation rows:", len(X_validation))
print("Final test rows:", len(X_test))

print("Original input features:", len(feature_columns))
print("Processed features:", len(feature_names))

print("Selected classification threshold:", best_threshold)

print("\nFINAL TEST PERFORMANCE")
print("----------------------")

print(
    "Accuracy:",
    round(final_balanced_results["Accuracy"], 4)
)

print(
    "Precision:",
    round(final_balanced_results["Precision"], 4)
)

print(
    "Recall:",
    round(final_balanced_results["Recall"], 4)
)

print(
    "F1 Score:",
    round(final_balanced_results["F1 Score"], 4)
)

print(
    "ROC-AUC:",
    round(final_balanced_results["ROC-AUC"], 4)
)

print("\nFEATURE ENGINEERING AND MODEL TRAINING COMPLETED")
