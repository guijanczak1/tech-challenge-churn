"""Configuração da API de churn (US-002).

Leitura via variáveis de ambiente (com suporte a ``.env`` via ``python-dotenv``).
Expõe os caminhos dos artefatos e o threshold de negócio, validando que o
threshold esteja em ``[0, 1]`` no startup com uma mensagem de erro clara.

Variáveis de ambiente suportadas:
- ``PREPROCESSOR_PATH``: caminho do ``preprocessor.pkl`` (default: ``models/``).
- ``MLP_WEIGHTS_PATH``: caminho do ``mlp_weights.pt`` (default: ``models/``).
- ``CHURN_THRESHOLD``: threshold de negócio em ``[0, 1]`` (default: ``0.45``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Carrega um eventual arquivo .env para as variáveis de ambiente.
load_dotenv()

# Raiz do repositório: app/ fica em <repo>/app, então parent.parent = <repo>.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Threshold de negócio default: custo mínimo em ``models/cost_analysis.csv``.
DEFAULT_THRESHOLD: float = 0.45


@dataclass(frozen=True)
class Settings:
    """Configurações da API resolvidas a partir do ambiente."""

    preprocessor_path: Path
    mlp_weights_path: Path
    threshold: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError(
                "CHURN_THRESHOLD deve estar em [0, 1]; "
                f"recebido {self.threshold!r}."
            )


def _resolve_threshold() -> float:
    """Lê e valida ``CHURN_THRESHOLD`` (default 0.45) como float."""
    raw = os.environ.get("CHURN_THRESHOLD")
    if raw is None or raw.strip() == "":
        return DEFAULT_THRESHOLD
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"CHURN_THRESHOLD inválido (não numérico): {raw!r}."
        ) from exc


def get_settings() -> Settings:
    """Constrói as ``Settings`` a partir do ambiente, validando o threshold.

    Levanta ``ValueError`` (mensagem clara) se o threshold não for numérico ou
    estiver fora de ``[0, 1]``, de modo que o startup da app não suba inválido.
    """
    return Settings(
        preprocessor_path=Path(
            os.environ.get("PREPROCESSOR_PATH", MODELS_DIR / "preprocessor.pkl")
        ),
        mlp_weights_path=Path(
            os.environ.get("MLP_WEIGHTS_PATH", MODELS_DIR / "mlp_weights.pt")
        ),
        threshold=_resolve_threshold(),
    )


# Instância resolvida no import (startup). Validar aqui faz o app falhar cedo
# com erro claro caso o threshold esteja inválido.
settings: Settings = get_settings()

# Compatibilidade retroativa com US-001 (constantes ainda referenciadas).
PREPROCESSOR_PATH: Path = settings.preprocessor_path
MLP_WEIGHTS_PATH: Path = settings.mlp_weights_path
