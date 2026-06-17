"""Fixtures compartilhadas dos testes da API de churn.

- ``valid_customer``: payload válido (cópia do exemplo do schema, em formato
  raw com os nomes de coluna esperados pela API).
- ``client``: ``TestClient`` dentro de um ``with`` para disparar o ``lifespan``
  (carga dos artefatos) — sem isso, ``app.state.model`` não é populado.
- ``churn_model``: o ``ChurnModel`` carregado uma vez para os smoke tests.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.model import ChurnModel
from app.schemas import _CUSTOMER_EXAMPLE


@pytest.fixture
def valid_customer() -> dict[str, object]:
    """Payload válido de um cliente (cópia do exemplo do schema)."""
    return dict(_CUSTOMER_EXAMPLE)


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    """TestClient com lifespan ativo (artefatos carregados em app.state)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def churn_model() -> ChurnModel:
    """ChurnModel carregado do disco (preprocessor + MLP)."""
    settings = config.get_settings()
    return ChurnModel.load(
        preprocessor_path=settings.preprocessor_path,
        weights_path=settings.mlp_weights_path,
        threshold=settings.threshold,
    )
