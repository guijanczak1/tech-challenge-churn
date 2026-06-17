# Imagem da API de inferência de churn (FastAPI + uvicorn).
# Empacota a app (app/), o código consumido (src/) e os artefatos (models/),
# instala as dependências do pyproject.toml e sobe o serviço com uvicorn.
FROM python:3.11-slim

# - PYTHONUNBUFFERED: logs vão direto para stdout (importante em container).
# - PYTHONDONTWRITEBYTECODE: não gera .pyc.
# - PIP_NO_CACHE_DIR: imagem menor.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Copia metadados de projeto + código necessário para a instalação das deps.
# (src/ é importado em runtime como `from src...`, então precisa estar no
# diretório de trabalho; app/ é o pacote da API.)
COPY pyproject.toml ./
COPY src/ ./src/
COPY app/ ./app/

# Instala as dependências declaradas no pyproject.toml.
RUN pip install --upgrade pip && pip install .

# Artefatos treinados (preprocessor.pkl + mlp_weights.pt) carregados no startup.
COPY models/ ./models/

# Roda como usuário não-root.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Sem --reload em container. Respeita $PORT (default 8000) para PaaS que
# injetam a porta via env (ex.: Cloud Run, Render, Heroku).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

