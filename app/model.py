"""Carga dos artefatos e inferência da MLP de churn.

Os artefatos são carregados UMA vez (no startup, ver ``app/main.py``) e
reutilizados por todas as requisições.

Detalhes importantes dos artefatos:
- ``preprocessor.pkl`` é um ``ColumnTransformer`` salvo com joblib; precisa de
  ``joblib.load`` (pickle puro pode falhar).
- ``mlp_weights.pt`` é um ``state_dict`` (não o módulo serializado): a MLP é
  reconstruída a partir de ``src.models.mlp_torch.MLP`` com os hiperparâmetros
  de ``src.config.settings`` e então ``load_state_dict``.
- ``input_dim`` é inferido de ``len(preprocessor.get_feature_names_out())``
  (=232), nunca hardcoded.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config.settings import MLP_DROPOUT, MLP_HIDDEN_DIMS
from src.models.mlp_torch import MLP

logger = logging.getLogger(__name__)


class ChurnModel:
    """Wrapper de inferência: preprocessor + MLP carregados em memória."""

    def __init__(
        self,
        preprocessor,
        model: torch.nn.Module,
        input_dim: int,
        threshold: float,
    ) -> None:
        self.preprocessor = preprocessor
        self.model = model
        self.input_dim = input_dim
        self.threshold = threshold
        # Colunas raw esperadas pelo preprocessor, na ordem correta.
        self.feature_names_in: list[str] = list(preprocessor.feature_names_in_)

    @classmethod
    def load(
        cls,
        preprocessor_path: str | Path,
        weights_path: str | Path,
        threshold: float,
    ) -> "ChurnModel":
        """Carrega os artefatos do disco e reconstrói a MLP.

        Levanta (e loga) uma exceção se qualquer artefato faltar ou falhar,
        de modo que o startup da app não suba com um modelo inválido.
        """
        preprocessor_path = Path(preprocessor_path)
        weights_path = Path(weights_path)

        if not preprocessor_path.exists():
            logger.error("Preprocessor não encontrado: %s", preprocessor_path)
            raise FileNotFoundError(f"Preprocessor não encontrado: {preprocessor_path}")
        if not weights_path.exists():
            logger.error("Pesos da MLP não encontrados: %s", weights_path)
            raise FileNotFoundError(f"Pesos da MLP não encontrados: {weights_path}")

        try:
            preprocessor = joblib.load(preprocessor_path)
        except Exception:
            logger.exception("Falha ao carregar o preprocessor (%s)", preprocessor_path)
            raise

        # input_dim inferido das features de saída do preprocessor (=232).
        input_dim = len(preprocessor.get_feature_names_out())

        try:
            state_dict = torch.load(weights_path, map_location="cpu")
            model = MLP(
                input_dim=input_dim,
                hidden_dims=MLP_HIDDEN_DIMS,
                dropout=MLP_DROPOUT,
            )
            model.load_state_dict(state_dict)
            model.eval()
        except Exception:
            logger.exception("Falha ao reconstruir/carregar a MLP (%s)", weights_path)
            raise

        logger.info(
            "Artefatos carregados | input_dim=%d | n_features_in=%d | threshold=%.2f",
            input_dim,
            len(preprocessor.feature_names_in_),
            threshold,
        )
        return cls(preprocessor, model, input_dim, threshold)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidade de churn (sigmoid do logit) para cada linha do df."""
        features = self.preprocessor.transform(df)
        tensor = torch.tensor(np.asarray(features), dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits)
        return probs.cpu().numpy()
