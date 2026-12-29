# Healthcare Claims Analytics & Machine Learning

## Project Overview

An end-to-end healthcare claims analytics and machine learning project that combines data engineering, exploratory data analysis, business intelligence, and predictive modeling.

The project analyzes synthetic healthcare claims data and provides an interactive application for exploring claim performance and estimating potential claim denial risk.

## Business Objectives

- Analyze healthcare claims and financial performance.
- Understand claim approval and denial patterns.
- Identify differences across providers, insurance plans, diagnoses, and procedures.
- Develop a machine learning model to identify potentially denied claims.
- Present analytical results through interactive dashboards and a web application.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, SQL |
| Database | PostgreSQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Database Connectivity | SQLAlchemy, Psycopg2 |
| Interactive Application | Streamlit |
| Business Intelligence | Power BI |
| Version Control | Git, GitHub |

## Project Structure

```text
Healthcare Claims Analytics/
│
├── data/
│   └── generated/
│
├── models/
│   ├── balanced_logistic_regression.pkl
│   ├── preprocessor.pkl
│   ├── feature_columns.pkl
│   └── model evaluation outputs
│
├── python_eda/
│   ├── 01_explore_claims.py
│   ├── 02_generate_synthetic_data.py
│   ├── 03_load_data_to_postgres.py
│   ├── 04_load_claims_to_postgres.py
│   └── 05_feature_engineering.py
│
├── streamlit_app/
│   ├── app.py
│   ├── home.py
│   ├── prediction.py
│   ├── results.py
│   ├── model_insights.py
│   └── data_explorer.py
│
├── .gitignore
├── db_config.py
└── requirements.txt
```

## Dataset

The project uses synthetically generated healthcare claims data.

- 5,000 claims
- 1,000 members
- Claim, member, provider, diagnosis, and procedure information
- Financial attributes including billed, allowed, paid, and adjustment amounts

No real patient data is used.

## Machine Learning

A Balanced Logistic Regression model was developed to estimate potential claim denial risk.

The classification threshold was selected using validation data.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 50.10% |
| Precision | 26.57% |
| Recall | 74.88% |
| F1 Score | 39.22% |
| ROC-AUC | 62.49% |

The model demonstrates modest predictive signal. Its relatively low precision indicates a high number of false-positive predictions.

It is an exploratory decision-support demonstration, not a production-ready claims adjudication system.

## Streamlit Application

The application includes five pages:

1. **Home:** Project overview and application navigation.
2. **Claim Prediction:** Estimate potential denial risk for an individual claim.
3. **Prediction Results:** Review prediction history and results during the current application session.
4. **Model Insights:** Explore model metrics, confusion matrix, and limitations.
5. **Claims Data Explorer:** Explore claims through filters, KPIs, charts, and CSV export.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd "Healthcare Claims Analytics"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure PostgreSQL

Create the required PostgreSQL database and tables.

Configure your local Streamlit credentials in:

`.streamlit/secrets.toml`

Do not upload this file to GitHub. Use the project's `.gitignore` exclusions.

### 6. Run the Streamlit application

```bash
python -m streamlit run streamlit_app/app.py
```

## Important Limitations

- The dataset is synthetic and does not represent actual healthcare claims.
- Model performance is exploratory and requires further improvement.
- False-positive predictions are relatively high.
- Prediction history is maintained in the current Streamlit session and is not permanently stored.
- The application must not be used for real-world claim denial or clinical decisions.

## Project Focus

This project demonstrates practical experience across:

- Data engineering and PostgreSQL integration
- Exploratory data analysis
- Data preprocessing and feature engineering
- Machine learning model development and evaluation
- Interactive business intelligence
- Python application development
- End-to-end analytical workflows
