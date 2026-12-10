import io
import requests
import pandas as pd
from prefect import flow, task, get_run_logger
from prefect.blocks.system import Secret
from sklearn.preprocessing import MinMaxScaler


@task
def ingest_data():
    logger = get_run_logger()

    # Retrieve the private GitHub token from the Prefect Secret block.
    token = Secret.load("github-token").get()
    if not token:
        raise ValueError("The Prefect Secret block 'github-token' is empty")

    url = (
        "https://api.github.com/repos/"
        "Amitk741-bot/data-engineering-assignment/"
        "contents/healthcare_fraud_detection.csv"
    )

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.raw",
        "X-GitHub-Api-Version": "2022-11-28"
    }

    response = requests.get(url, headers=headers, timeout=60)
    logger.info(f"GitHub API HTTP status: {response.status_code}")
    response.raise_for_status()

    df = pd.read_csv(io.BytesIO(response.content))
    logger.info(f"Dataset ingested: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


@task
def preprocess_data(df):
    logger = get_run_logger()
    df = df.copy()

    df["Insurance_Type"] = df["Insurance_Type"].fillna("Unknown")
    df["Provider_Specialty"] = df["Provider_Specialty"].fillna("Unknown")
    df["Prior_Visits_12m"] = df["Prior_Visits_12m"].fillna(
        df["Prior_Visits_12m"].median()
    )

    df["Claim_Submission_Date"] = pd.to_datetime(
        df["Claim_Submission_Date"], errors="coerce"
    )
    df["Procedure_Code"] = df["Procedure_Code"].astype(str)

    logger.info("Missing values after cleaning:")
    logger.info(str(df.isnull().sum().to_dict()))

    scaler = MinMaxScaler()
    numeric_cols = [
        "Patient_Age", "Claim_Amount",
        "Approved_Amount", "Length_of_Stay"
    ]
    df[[col + "_Normalized" for col in numeric_cols]] = (
        scaler.fit_transform(df[numeric_cols])
    )

    logger.info("Preprocessing and normalization completed")
    return df


@task
def perform_eda(df):
    logger = get_run_logger()

    logger.info("Dataset summary statistics:")
    logger.info("\\n" + df.describe().to_string())

    logger.info("Claim status distribution:")
    logger.info("\\n" + df["Claim_Status"].value_counts().to_string())

    logger.info("Fraud label distribution:")
    logger.info("\\n" + df["Is_Fraud"].value_counts().to_string())

    logger.info("Numeric feature correlations:")
    logger.info(
        "\\n" + df.select_dtypes(include="number").corr().round(3).to_string()
    )

    logger.info("EDA completed successfully")
    return True


@flow(name="Healthcare Claims Analytics Pipeline", log_prints=True)
def healthcare_claims_pipeline():
    logger = get_run_logger()
    logger.info("Starting Healthcare Claims DataOps pipeline")

    df = ingest_data()
    df_clean = preprocess_data(df)
    perform_eda(df_clean)

    logger.info("Healthcare Claims pipeline completed successfully")


if __name__ == "__main__":
    healthcare_claims_pipeline()
