"""Teste de schema (pandera) do DataFrame de features.

Valida que o DataFrame montado a partir de ``Customer.to_feature_dict()`` (o
mesmo consumido pelo preprocessor) bate com um ``pandera.DataFrameSchema``:
colunas esperadas, ordem e tipos (numéricos vs string).
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pytest

from app.schemas import RAW_FEATURE_COLUMNS, Customer

# Colunas numéricas (grupo "num" do preprocessor); as demais são string.
_NUMERIC_COLUMNS = {"Tenure Months", "Total Charges"}

# Schema esperado: numéricas como float, categóricas (17, incl. Monthly Charges)
# como string. ``ordered`` garante a ordem canônica.
FEATURE_SCHEMA = pa.DataFrameSchema(
    {
        col: pa.Column(float if col in _NUMERIC_COLUMNS else str, nullable=False)
        for col in RAW_FEATURE_COLUMNS
    },
    ordered=True,
    strict=True,
)


def _build_frame(customers: list[Customer]) -> pd.DataFrame:
    frame = pd.DataFrame([c.to_feature_dict() for c in customers])
    return frame[list(RAW_FEATURE_COLUMNS)]


def test_feature_frame_matches_schema(valid_customer) -> None:
    """O DataFrame de features valida contra o schema pandera."""
    customer = Customer.model_validate(valid_customer)
    frame = _build_frame([customer])

    validated = FEATURE_SCHEMA.validate(frame)

    assert list(validated.columns) == list(RAW_FEATURE_COLUMNS)
    assert validated["Monthly Charges"].dtype == object  # string c/ vírgula
    assert pd.api.types.is_float_dtype(validated["Tenure Months"])
    assert pd.api.types.is_float_dtype(validated["Total Charges"])


def test_schema_rejects_wrong_type(valid_customer) -> None:
    """Tipo errado em coluna numérica é rejeitado pelo schema."""
    customer = Customer.model_validate(valid_customer)
    frame = _build_frame([customer])
    # Quebra o tipo: Tenure Months vira string.
    frame["Tenure Months"] = frame["Tenure Months"].astype(str)

    with pytest.raises(pa.errors.SchemaError):
        FEATURE_SCHEMA.validate(frame)
