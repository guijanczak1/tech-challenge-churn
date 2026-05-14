SEED: int = 42
TARGET_COLUMN: str = "Churn Value"
TEST_SIZE: float = 0.2
VAL_SIZE: float = 0.1

MLFLOW_EXPERIMENT: str = "telco-churn-prediction"

LEAKAGE_COLS = [
    "Churn Label",
    "Churn Score",
    "Churn Reason",
    "CLTV",
]

DROP_COLS = [
    "CustomerID",
    "Count",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Zip Code",
    "City",
    "State",
    "Country",
]

COST_FALSE_NEGATIVE: int = 500
COST_FALSE_POSITIVE: int = 50

MLP_HIDDEN_DIMS = (128, 64, 32)
MLP_DROPOUT: float = 0.5
MLP_BATCH_SIZE: int = 64
MLP_EPOCHS: int = 200
MLP_LR: float = 1e-4
MLP_PATIENCE: int = 15