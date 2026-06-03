"""Configuração da API de churn.

Por enquanto expõe os caminhos dos artefatos e o threshold de negócio
default (0.45, custo mínimo em ``models/cost_analysis.csv``). A leitura via
variáveis de ambiente é endurecida em US-002.
"""

from pathlib import Path

# Raiz do repositório: app/ fica em <repo>/app, então parent.parent = <repo>.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.pkl"
MLP_WEIGHTS_PATH: Path = MODELS_DIR / "mlp_weights.pt"

# Threshold de negócio default (custo mínimo). Configurável em US-002.
DEFAULT_THRESHOLD: float = 0.45
