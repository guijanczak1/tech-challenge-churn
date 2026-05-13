from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_PATH / "raw"
PROCESSED_DATA_PATH = DATA_PATH / "processed"

MODELS_PATH = PROJECT_ROOT / "models"
BASELINES_PATH = MODELS_PATH / "baselines"
MLP_PATH = MODELS_PATH / "mlp"

# Dataset Telco Customer Churn - IBM
TARGET_COLUMN = "Churn"
DATASET_FILENAME = "Telco-Customer-Churn.csv"

RANDOM_STATE = 42
N_FOLDS = 5