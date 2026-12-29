import sys
from pathlib import Path

import pandas as pd

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python import path
sys.path.append(str(PROJECT_ROOT))

# Import existing PostgreSQL connection
from db_config import engine

# Locate generated CSV files
DATA_DIR = PROJECT_ROOT / "data" / "generated"

print("Healthcare Claims Analytics")
print("----------------------------")
print("Project directory:", PROJECT_ROOT)
print("CSV directory:", DATA_DIR)

# Check whether the CSV directory exists
if DATA_DIR.exists():
    print("\nCSV directory found successfully.")
else:
    raise FileNotFoundError(
        f"CSV directory not found: {DATA_DIR}"
    )

# Read generated CSV files into Pandas DataFrames

members_df = pd.read_csv(DATA_DIR / "members.csv")
providers_df = pd.read_csv(DATA_DIR / "providers.csv")
diagnoses_df = pd.read_csv(DATA_DIR / "diagnoses.csv")
procedures_df = pd.read_csv(DATA_DIR / "procedures.csv")
claims_df = pd.read_csv(DATA_DIR / "claims.csv")

print("\nCSV FILES LOADED SUCCESSFULLY")
print("------------------------------")

print("Members:", members_df.shape)
print("Providers:", providers_df.shape)
print("Diagnoses:", diagnoses_df.shape)
print("Procedures:", procedures_df.shape)
print("Claims:", claims_df.shape)

# Load reference datasets into PostgreSQL

print("\nLOADING REFERENCE TABLES")
print("------------------------")

members_df.to_sql(
    name="members",
    con=engine,
    schema="claims_ml",
    if_exists="append",
    index=False
)

print("Members loaded:", len(members_df))

providers_df.to_sql(
    name="providers",
    con=engine,
    schema="claims_ml",
    if_exists="append",
    index=False
)

print("Providers loaded:", len(providers_df))

diagnoses_df.to_sql(
    name="diagnoses",
    con=engine,
    schema="claims_ml",
    if_exists="append",
    index=False
)

print("Diagnoses loaded:", len(diagnoses_df))

procedures_df.to_sql(
    name="procedures",
    con=engine,
    schema="claims_ml",
    if_exists="append",
    index=False
)

print("Procedures loaded:", len(procedures_df))

print("\nREFERENCE TABLE LOADING COMPLETED")

