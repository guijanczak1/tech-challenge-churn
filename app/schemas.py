"""Schemas Pydantic da API.

Placeholder para US-001 — os schemas de entrada (cliente único + lote) e de
saída são detalhados em US-003/US-004.
"""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Resposta do health check (detalhado em US-005)."""

    status: str
    model_loaded: bool
    threshold: float
