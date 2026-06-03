"""Aplicação FastAPI de inferência de churn.

Os artefatos (preprocessor + MLP) são carregados UMA vez no startup, via
``lifespan``, e guardados em ``app.state`` para reuso por toda requisição.
Os endpoints ``/predict`` (US-004) e ``/health`` (US-005) usam esses artefatos.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status

from app import config
from app.logging_config import configure_logging
from app.model import ChurnModel
from app.schemas import (
    ChurnPrediction,
    Customer,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger(__name__)


def _predict_customers(
    model: ChurnModel, customers: list[Customer]
) -> list[ChurnPrediction]:
    """Roda a inferência para uma lista de clientes (ordem preservada).

    Monta o ``DataFrame`` com as colunas na ordem/nomes esperados pelo
    preprocessor, aplica ``transform`` + MLP + sigmoid e converte cada
    probabilidade em label usando o threshold de negócio (``prob >= threshold``).
    """
    threshold = model.threshold
    # DataFrame na ordem canônica e reindexado pelas colunas do preprocessor.
    frame = pd.DataFrame([c.to_feature_dict() for c in customers])
    frame = frame[model.feature_names_in]

    try:
        probs = model.predict_proba(frame)
    except Exception:
        logger.exception(
            "Falha na inferência de churn | batch_size=%d", len(customers)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erro ao processar a predição de churn.",
        ) from None

    return [
        ChurnPrediction(
            churn_probability=float(prob),
            churn_label=bool(prob >= threshold),
            threshold=threshold,
        )
        for prob in probs
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega os artefatos no startup e os disponibiliza em ``app.state``."""
    configure_logging()
    logger.info("Iniciando API de churn — carregando artefatos…")
    # Resolve e valida as configurações (threshold em [0, 1]) no startup.
    settings = config.get_settings()
    app.state.settings = settings
    app.state.model = ChurnModel.load(
        preprocessor_path=settings.preprocessor_path,
        weights_path=settings.mlp_weights_path,
        threshold=settings.threshold,
    )
    logger.info("API pronta.")
    yield
    logger.info("Encerrando API de churn.")


app = FastAPI(
    title="Churn Inference API",
    description="Inferência de churn (Telco) com preprocessor + MLP PyTorch.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check do serviço e dos artefatos",
)
def health(request: Request) -> HealthResponse:
    """Indica se o serviço subiu e os artefatos foram carregados.

    Não executa inferência nem depende de payload: apenas reflete o estado
    resolvido no startup (``app.state``). ``model_loaded`` é ``True`` quando o
    ``ChurnModel`` foi carregado com sucesso no ``lifespan``.
    """
    model = getattr(request.app.state, "model", None)
    settings = getattr(request.app.state, "settings", None)
    threshold = (
        settings.threshold if settings is not None else config.get_settings().threshold
    )
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        threshold=threshold,
    )


@app.post(
    "/predict",
    response_model=ChurnPrediction | PredictResponse,
    summary="Prediz churn para um cliente ou um lote de clientes",
)
def predict(
    payload: Customer | PredictRequest,
    request: Request,
) -> ChurnPrediction | PredictResponse:
    """Prediz churn para um único cliente ou um lote.

    - Corpo = um cliente (campos raw) → retorna um ``ChurnPrediction``.
    - Corpo = ``{"customers": [...]}`` → retorna ``PredictResponse`` com a
      lista de predições alinhada à ordem da entrada.
    """
    model: ChurnModel = request.app.state.model

    if isinstance(payload, PredictRequest):
        predictions = _predict_customers(model, payload.customers)
        return PredictResponse(predictions=predictions)

    return _predict_customers(model, [payload])[0]
