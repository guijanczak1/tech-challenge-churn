"""Schemas Pydantic da API de churn.

US-003 — schema de entrada (cliente único + lote):
- ``Customer`` aceita as 19 colunas raw do Telco com os nomes/ordem esperados
  pelo ``preprocessor`` (ver ``feature_names_in_``). Os nomes têm espaços, então
  cada campo usa ``alias`` igual ao nome raw da coluna.
- Tipos: ``Tenure Months`` e ``Total Charges`` numéricos; as outras 17 features
  são string — INCLUSIVE ``Monthly Charges`` (string com vírgula decimal, ex.
  ``'19,85'``).
- Colunas faltando → erro de validação (422) listando o que faltou (campos sem
  default são obrigatórios).
- Colunas extras desconhecidas são ignoradas (warning logado).

A resposta da predição (``ChurnPrediction``) é detalhada em US-004.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)

# Tamanho máximo de lote por request (acima → 422).
MAX_BATCH_SIZE: int = 1000

# Ordem canônica das 19 colunas raw esperadas pelo preprocessor
# (espelha ``preprocessor.feature_names_in_``). Usada para montar o dict de
# features na ordem certa antes de ``transform`` (US-004).
RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Tenure Months",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charges",
    "Total Charges",
)

# Exemplo válido (aparece no Swagger via ``json_schema_extra``). Usa os nomes
# raw das colunas (aliases), que é o formato consumido pela API.
_CUSTOMER_EXAMPLE: dict[str, object] = {
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "Tenure Months": 12,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "Yes",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": "89,10",
    "Total Charges": 1070.5,
}


class Customer(BaseModel):
    """Features raw de um cliente Telco (19 colunas).

    Os campos usam ``alias`` igual ao nome raw da coluna (com espaços). Aceita
    tanto o alias (``"Tenure Months"``) quanto o nome do campo
    (``populate_by_name=True``). Colunas desconhecidas são ignoradas
    (``extra="ignore"``) com um warning logado.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",
        json_schema_extra={"example": _CUSTOMER_EXAMPLE},
    )

    # Numéricas (grupo "num" do preprocessor).
    tenure_months: float = Field(alias="Tenure Months")
    total_charges: float = Field(alias="Total Charges")

    # Categóricas (grupo "cat", 17) — todas string, inclusive Monthly Charges
    # (vírgula decimal, ex. "19,85").
    gender: str = Field(alias="Gender")
    senior_citizen: str = Field(alias="Senior Citizen")
    partner: str = Field(alias="Partner")
    dependents: str = Field(alias="Dependents")
    phone_service: str = Field(alias="Phone Service")
    multiple_lines: str = Field(alias="Multiple Lines")
    internet_service: str = Field(alias="Internet Service")
    online_security: str = Field(alias="Online Security")
    online_backup: str = Field(alias="Online Backup")
    device_protection: str = Field(alias="Device Protection")
    tech_support: str = Field(alias="Tech Support")
    streaming_tv: str = Field(alias="Streaming TV")
    streaming_movies: str = Field(alias="Streaming Movies")
    contract: str = Field(alias="Contract")
    paperless_billing: str = Field(alias="Paperless Billing")
    payment_method: str = Field(alias="Payment Method")
    monthly_charges: str = Field(alias="Monthly Charges")

    @model_validator(mode="before")
    @classmethod
    def _warn_unknown_columns(cls, data: object) -> object:
        """Loga (warning) colunas desconhecidas — elas são ignoradas."""
        if isinstance(data, dict):
            known = (
                set(RAW_FEATURE_COLUMNS)
                | {f.alias for f in cls.model_fields.values() if f.alias}
                | set(cls.model_fields.keys())
            )
            # Só avisa se o payload parece um cliente (tem ao menos um campo
            # conhecido). Isso evita ruído quando a union tenta validar um lote
            # (``{"customers": [...]}``) como se fosse um único cliente.
            looks_like_customer = any(k in known for k in data)
            extras = [str(k) for k in data if k not in known]
            if extras and looks_like_customer:
                logger.warning(
                    "Colunas desconhecidas ignoradas no input: %s",
                    ", ".join(sorted(extras)),
                )
        return data

    def to_feature_dict(self) -> dict[str, object]:
        """Retorna ``{nome_raw_da_coluna: valor}`` na ordem canônica.

        Usado por US-004 para montar o ``pandas.DataFrame`` com as colunas na
        ordem/nomes esperados pelo preprocessor antes de ``transform``.
        """
        by_alias = self.model_dump(by_alias=True)
        return {col: by_alias[col] for col in RAW_FEATURE_COLUMNS}


class PredictRequest(BaseModel):
    """Lote de clientes para predição (1 a ``MAX_BATCH_SIZE``)."""

    model_config = ConfigDict(
        json_schema_extra={"example": {"customers": [_CUSTOMER_EXAMPLE]}},
    )

    customers: list[Customer] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=(
            "Lista de clientes (mínimo 1, máximo "
            f"{MAX_BATCH_SIZE}). Acima do máximo retorna 422."
        ),
    )


class ChurnPrediction(BaseModel):
    """Resultado da predição de churn para um cliente.

    - ``churn_probability``: probabilidade (sigmoid do logit) em [0, 1].
    - ``churn_label``: ``True`` quando ``churn_probability >= threshold``
      (cliente propenso a churn).
    - ``threshold``: threshold de negócio efetivamente usado (default 0.45).
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "churn_probability": 0.7261,
                "churn_label": True,
                "threshold": 0.45,
            }
        }
    )

    churn_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Probabilidade de churn em [0, 1].",
    )
    churn_label: bool = Field(
        description="True = propenso a churn (probabilidade >= threshold).",
    )
    threshold: float = Field(
        description="Threshold de negócio usado para definir o label.",
    )


class PredictResponse(BaseModel):
    """Resposta de um lote: predições alinhadas à ordem da entrada."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "predictions": [
                    {
                        "churn_probability": 0.7261,
                        "churn_label": True,
                        "threshold": 0.45,
                    }
                ]
            }
        }
    )

    predictions: list[ChurnPrediction]


class HealthResponse(BaseModel):
    """Resposta do health check (detalhado em US-005)."""

    status: str
    model_loaded: bool
    threshold: float
