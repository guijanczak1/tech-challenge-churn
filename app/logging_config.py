"""Configuração de logging da API.

Versão mínima para US-001 (logging estruturado completo + middleware em
US-006). Garante que a aplicação use ``logging`` em vez de ``print``.
"""

import logging

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configura o logging raiz uma única vez."""
    global _configured
    if _configured:
        return
    logging.basicConfig(level=level, format=_LOG_FORMAT)
    _configured = True
