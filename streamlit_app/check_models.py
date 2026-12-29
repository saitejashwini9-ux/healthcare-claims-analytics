
from pathlib import Path
import joblib

# Locate the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

files = [
    "balanced_logistic_regression.pkl",
    "preprocessor.pkl",
    "feature_columns.pkl",
    "selected_classification_threshold.pkl"
]

print("HEALTHCARE CLAIMS - MODEL VERIFICATION")
print("--------------------------------------")

for filename in files:
    path = MODEL_DIR / filename

    if path.exists():
        try:
            artifact = joblib.load(path)
            print(f"\nFile: {filename}")
            print(f"Status: Loaded successfully")
            print(f"Type: {type(artifact).__name__}")

            if filename == "feature_columns.pkl":
                print(f"Features: {artifact}")

            if filename == "selected_classification_threshold.pkl":
                print(f"Threshold: {artifact}")

        except Exception as error:
            print(f"\nFile: {filename}")
            print(f"Loading error: {error}")
    else:
        print(f"\nMissing file: {filename}")
