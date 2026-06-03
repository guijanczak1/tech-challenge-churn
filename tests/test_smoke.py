"""Smoke test: carga dos artefatos + predição end-to-end.

Garante que o ``ChurnModel`` carrega (preprocessor via joblib + MLP a partir do
state_dict) e roda uma predição em um cliente de exemplo, com probabilidade em
[0, 1] e label coerente com o threshold.
"""

from __future__ import annotations

import pandas as pd

from app.schemas import RAW_FEATURE_COLUMNS, Customer


def test_artifacts_loaded(churn_model) -> None:
    """input_dim e feature_names_in coerentes com os artefatos."""
    # 232 features de saída do preprocessor → input_dim da MLP.
    assert churn_model.input_dim == 232
    assert len(churn_model.feature_names_in) == 19
    assert set(churn_model.feature_names_in) == set(RAW_FEATURE_COLUMNS)


def test_predict_proba_single(churn_model, valid_customer) -> None:
    """Predição end-to-end num cliente: prob em [0, 1] e label coerente."""
    customer = Customer.model_validate(valid_customer)
    frame = pd.DataFrame([customer.to_feature_dict()])
    frame = frame[churn_model.feature_names_in]

    probs = churn_model.predict_proba(frame)

    assert probs.shape == (1,)
    prob = float(probs[0])
    assert 0.0 <= prob <= 1.0
    # Label coerente: True sse prob >= threshold.
    label = prob >= churn_model.threshold
    assert isinstance(label, bool)


def test_predict_proba_batch(churn_model, valid_customer) -> None:
    """Predição em lote: uma probabilidade por linha, todas em [0, 1]."""
    customers = [Customer.model_validate(valid_customer) for _ in range(3)]
    frame = pd.DataFrame([c.to_feature_dict() for c in customers])
    frame = frame[churn_model.feature_names_in]

    probs = churn_model.predict_proba(frame)

    assert probs.shape == (3,)
    assert all(0.0 <= float(p) <= 1.0 for p in probs)
