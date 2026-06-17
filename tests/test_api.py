"""Testes de API via TestClient (httpx).

Cobre ``GET /health`` (200), ``POST /predict`` válido (200, corpo no schema),
lote válido (200, lista alinhada) e casos inválidos (422: coluna faltando e
lote acima do limite).
"""

from __future__ import annotations

from app.schemas import MAX_BATCH_SIZE


def test_health_ok(client) -> None:
    """GET /health → 200 com status/model_loaded/threshold."""
    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0.0 <= body["threshold"] <= 1.0
    # Latência exposta pelo middleware (US-006).
    assert "X-Process-Time-ms" in resp.headers


def test_predict_single_valid(client, valid_customer) -> None:
    """POST /predict (cliente único) → 200 no schema ChurnPrediction."""
    resp = client.post("/predict", json=valid_customer)

    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"churn_probability", "churn_label", "threshold"}
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_label"], bool)
    # Label coerente com o threshold devolvido.
    assert body["churn_label"] == (body["churn_probability"] >= body["threshold"])


def test_predict_batch_valid(client, valid_customer) -> None:
    """POST /predict (lote) → 200 com lista alinhada à ordem da entrada."""
    payload = {"customers": [valid_customer, valid_customer]}
    resp = client.post("/predict", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 2
    for pred in body["predictions"]:
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert isinstance(pred["churn_label"], bool)


def test_predict_missing_column(client, valid_customer) -> None:
    """Coluna obrigatória faltando → 422 listando o que faltou."""
    payload = dict(valid_customer)
    del payload["Contract"]

    resp = client.post("/predict", json=payload)

    assert resp.status_code == 422


def test_predict_batch_over_limit(client, valid_customer) -> None:
    """Lote acima de MAX_BATCH_SIZE → 422."""
    payload = {"customers": [valid_customer] * (MAX_BATCH_SIZE + 1)}

    resp = client.post("/predict", json=payload)

    assert resp.status_code == 422
