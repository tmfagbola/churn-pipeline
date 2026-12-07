from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw" / "telco-churn.csv"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Create dirs if they don't exist
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "Churn"
TEST_SIZE = 0.2
RANDOM_STATE = 42

MLFLOW_EXPERIMENT_NAME = "churn-prediction"
MODEL_NAME = "churn-predictor"