"""Configuração de logging estruturado da API (US-006).

Emite logs em formato **key=value** (estruturado, parseável por máquina) com
timestamp, nível, logger e mensagem. A aplicação usa exclusivamente ``logging``
(nunca ``print``). A configuração é idempotente (aplicada uma única vez).
"""

import logging

# Formato estruturado key=value: fácil de parsear (timestamp, nível, logger, msg).
_LOG_FORMAT = (
    'ts="%(asctime)s" level=%(levelname)s logger=%(name)s msg=%(message)s'
)
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configura o logging raiz uma única vez (formato estruturado key=value)."""
    global _configured
    if _configured:
        return
    logging.basicConfig(level=level, format=_LOG_FORMAT, datefmt=_DATE_FORMAT)
    _configured = True
