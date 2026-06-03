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
