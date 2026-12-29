
from pathlib import Path
import joblib

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")

print("DETAILED PREPROCESSOR INSPECTION")
print("=" * 55)

for name, transformer, columns in preprocessor.transformers_:

    print(f"\nTransformer: {name}")
    print(f"Columns: {columns}")

    if hasattr(transformer, "named_steps"):

        for step_name, step in transformer.named_steps.items():

            print(f"\n  Pipeline step: {step_name}")
            print(f"  Type: {type(step).__name__}")

            if hasattr(step, "categories_"):

                for column, categories in zip(columns, step.categories_):
                    print(f"\n  Accepted values for {column}:")
                    print(list(categories))

print("\nINSPECTION COMPLETE")
