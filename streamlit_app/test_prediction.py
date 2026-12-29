
from pathlib import Path
import joblib
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

# Load saved model artifacts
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

# Create one illustrative claim
sample_claim = {
    "billed_amount": 250.00,
    "age": 45,
    "gender": "Female",
    "region": "Central",
    "insurance_plan": "Standard",
    "claim_year": 2025,
    "claim_month": 6,
    "provider_id": 201,
    "diagnosis_id": 301,
    "procedure_id": 401
}

# Arrange input features in training order
input_df = pd.DataFrame(
    [sample_claim],
    columns=feature_columns
)

# Apply saved preprocessing
processed_input = preprocessor.transform(input_df)

# Generate prediction probability
probability = model.predict_proba(processed_input)[0][1]

# Apply saved threshold
prediction = int(probability >= threshold)

print("\nHEALTHCARE CLAIM DENIAL PREDICTION")
print("=" * 45)

print(f"Estimated denial probability: {probability:.4f}")
print(f"Decision threshold: {threshold}")
print(f"Predicted class: {prediction}")

if prediction == 1:
    print("Prediction: Potential Denial")
else:
    print("Prediction: Not Predicted as Denied")

print("\nTEST COMPLETED")
