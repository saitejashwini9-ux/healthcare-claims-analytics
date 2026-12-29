from sqlalchemy import create_engine
from getpass import getpass

password = getpass("Enter your PostgreSQL password: ")

DATABASE_URL = (
    f"postgresql+psycopg2://postgres:{password}"
    "@localhost:5432/healthcare_claims_analytics"
)

engine = create_engine(DATABASE_URL)