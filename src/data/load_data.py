import logging
import pandas as pd
from src.config.settings import TARGET_COLUMN, LEAKAGE_COLS, DROP_COLS

logger = logging.getLogger(__name__)


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()

    logger.info("Shape original: %s", df.shape)
    logger.info("Colunas encontradas: %s", df.columns.tolist())

    cols_to_drop = [c for c in LEAKAGE_COLS + DROP_COLS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    logger.info("Colunas removidas: %s", cols_to_drop)

    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(
            df["Total Charges"], errors="coerce"
        )
        df.dropna(subset=["Total Charges"], inplace=True)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Coluna target '{TARGET_COLUMN}' não encontrada. "
            f"Colunas disponíveis: {df.columns.tolist()}"
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    logger.info("Shape após limpeza: %s", df.shape)
    logger.info(
        "Distribuição do target: %s",
        df[TARGET_COLUMN].value_counts().to_dict(),
    )
    return df