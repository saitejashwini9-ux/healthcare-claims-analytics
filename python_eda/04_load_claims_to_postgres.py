
import sys
from pathlib import Path
import pandas as pd
from sqlalchemy import text

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from db_config import engine

DATA_DIR = PROJECT_ROOT / "data" / "generated"

CLAIMS_FILE = DATA_DIR / "claims.csv"

print("HEALTHCARE CLAIMS ANALYTICS")
print("---------------------------")


# ============================================================
# 2. LOAD NEW CLAIMS FROM CSV
# ============================================================

claims_df = pd.read_csv(CLAIMS_FILE)

print("\nCLAIMS LOADED FROM CSV")
print("---------------------")
print("Number of claims:", len(claims_df))
print("Columns:", claims_df.columns.tolist())


# ============================================================
# 3. VALIDATE CSV DATA
# ============================================================

assert len(claims_df) == 5000
assert claims_df["claim_id"].is_unique
assert not claims_df.isnull().any().any()

print("\nCSV VALIDATION PASSED")


# ============================================================
# 4. REFRESH CLAIMS TABLE
# ============================================================

print("\nREFRESHING POSTGRESQL CLAIMS TABLE")
print("----------------------------------")

try:

    with engine.begin() as connection:

        # Remove existing claims only.
        # The table structure and constraints remain intact.

        connection.execute(
            text("DELETE FROM claims_ml.claims")
        )

        # Insert the regenerated claims.
        claims_df.to_sql(
            name="claims",
            con=connection,
            schema="claims_ml",
            if_exists="append",
            index=False,
            chunksize=1000
        )

    print("Existing claims removed successfully.")
    print("New claims inserted successfully.")

except Exception as error:

    print("\nERROR WHILE REFRESHING CLAIMS")
    print("-----------------------------")
    print(error)
    raise


# ============================================================
# 5. VERIFY POSTGRESQL DATA
# ============================================================

print("\nPOSTGRESQL DATA VALIDATION")
print("--------------------------")

with engine.connect() as connection:

    result = connection.execute(
        text("""
            SELECT
                COUNT(*) AS total_claims,
                COUNT(DISTINCT claim_id) AS unique_claims,
                SUM(
                    CASE
                        WHEN claim_status = 'Denied'
                        THEN 1
                        ELSE 0
                    END
                ) AS denied_claims
            FROM claims_ml.claims
        """)
    ).fetchone()

    print("Total claims:", result[0])
    print("Unique claims:", result[1])
    print("Denied claims:", result[2])

    assert result[0] == 5000
    assert result[1] == 5000

print("\nCLAIMS TABLE REFRESH COMPLETED SUCCESSFULLY")
