import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config.settings import SEED, TARGET_COLUMN, TEST_SIZE, VAL_SIZE

logger = logging.getLogger(__name__)


def split_dataset(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=y_train,
        random_state=SEED,
    )

    logger.info(
        "Split — train: %d | val: %d | test: %d",
        len(X_train), len(X_val), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test