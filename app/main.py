"""Aplicação FastAPI de inferência de churn.

Os artefatos (preprocessor + MLP) são carregados UMA vez no startup, via
``lifespan``, e guardados em ``app.state`` para reuso por toda requisição.
Endpoints ``/predict`` e ``/health`` são adicionados em US-004/US-005.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import config
from app.logging_config import configure_logging
from app.model import ChurnModel

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega os artefatos no startup e os disponibiliza em ``app.state``."""
    configure_logging()
    logger.info("Iniciando API de churn — carregando artefatos…")
    app.state.model = ChurnModel.load(
        preprocessor_path=config.PREPROCESSOR_PATH,
        weights_path=config.MLP_WEIGHTS_PATH,
        threshold=config.DEFAULT_THRESHOLD,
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
