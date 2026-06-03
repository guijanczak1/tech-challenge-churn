# Tech Challenge — API de Inferência de Churn

API REST em **FastAPI** que serve uma rede neural (MLP em PyTorch) para prever
churn de clientes (dataset Telco Customer Churn — IBM). A API carrega o
preprocessor e os pesos da MLP **uma vez no startup**, valida a entrada com
Pydantic, aplica o **threshold de negócio (default 0.45)** e devolve a
probabilidade de churn + o label.

## Arquitetura

```
app/      Pacote da API FastAPI (consome os artefatos; não treina nada)
  main.py         Lifespan (carga dos artefatos), endpoints, middleware
  model.py        ChurnModel: preprocessor + MLP em memória, predict_proba
  schemas.py      Schemas Pydantic de entrada (Customer / lote) e saída
  config.py       Config via env (paths dos artefatos + threshold)
  logging_config.py  Logging estruturado key=value
src/      Código de treino/feature (importado em runtime, NÃO alterado pela API)
models/   Artefatos treinados: preprocessor.pkl + mlp_weights.pt
tests/    Testes pytest (smoke, schema pandera, API)
```

Artefatos (carregados 1x no startup):

- `models/preprocessor.pkl` — `ColumnTransformer` (carregado com `joblib`); 19
  colunas raw de entrada → 232 features.
- `models/mlp_weights.pt` — `state_dict` da MLP; a rede é reconstruída a partir
  de `src.models.mlp_torch.MLP` e `load_state_dict`.

## Endpoints

| Método | Rota       | Descrição                                                   |
|--------|------------|-------------------------------------------------------------|
| `GET`  | `/health`  | Liveness/readiness: `{status, model_loaded, threshold}`.    |
| `POST` | `/predict` | Predição para um cliente **ou** um lote (`{"customers":[]}`, máx. 1000). |

Resposta por cliente: `churn_probability` (0–1), `churn_label` (bool,
`true` = churn) e o `threshold` usado. Documentação interativa em `/docs`.

## Configuração (variáveis de ambiente)

| Variável            | Default               | Descrição                                  |
|---------------------|-----------------------|--------------------------------------------|
| `CHURN_THRESHOLD`   | `0.45`                | Threshold de decisão, em `[0, 1]`.         |
| `PREPROCESSOR_PATH` | `models/preprocessor.pkl` | Caminho do preprocessor.               |
| `MLP_WEIGHTS_PATH`  | `models/mlp_weights.pt`   | Caminho dos pesos da MLP.              |
| `PORT`              | `8000`                | Porta do servidor (usada no container).    |

## Rodando localmente

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make run          # uvicorn app.main:app --reload (porta 8000)
make lint         # ruff check + ruff format --check
make test         # pytest
```

Exemplo de chamada:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{
  "Tenure Months": 1, "Total Charges": 29.85, "Monthly Charges": "29,85",
  "Gender": "Female", "Senior Citizen": "No", "Partner": "Yes",
  "Dependents": "No", "Phone Service": "No",
  "Multiple Lines": "No phone service", "Internet Service": "DSL",
  "Online Security": "No", "Online Backup": "Yes",
  "Device Protection": "No", "Tech Support": "No", "Streaming TV": "No",
  "Streaming Movies": "No", "Contract": "Month-to-month",
  "Paperless Billing": "Yes", "Payment Method": "Electronic check"
}
JSON
```

## Deploy (container)

A API é empacotada num container Docker autocontido (app + `src/` + artefatos),
podendo ser publicada em qualquer nuvem que rode containers (Cloud Run, ECS,
Render, Railway, Fly.io, Kubernetes, etc.). Os passos abaixo são genéricos e
não amarram a nenhum provider.

### 1. Build local e teste

```bash
# Builda a imagem
docker build -t churn-api:latest .

# Sobe o container (mapeia a porta 8000) e checa o health
docker run --rm -p 8000:8000 churn-api:latest
curl -s http://localhost:8000/health   # {"status":"ok","model_loaded":true,"threshold":0.45}
```

Para sobrescrever o threshold:

```bash
docker run --rm -p 8000:8000 -e CHURN_THRESHOLD=0.5 churn-api:latest
```

### 2. Push para um registry

```bash
# Substitua <REGISTRY> pelo seu (Docker Hub, GHCR, ECR, GAR, ...)
docker tag churn-api:latest <REGISTRY>/churn-api:latest
docker push <REGISTRY>/churn-api:latest
```

### 3. Run na nuvem

Aponte o serviço de container do provider para a imagem publicada. Pontos de
atenção genéricos:

- **Porta**: o container escuta em `$PORT` (default `8000`). PaaS que injetam a
  porta via env (ex.: Cloud Run, Heroku, Render) funcionam sem ajuste.
- **Health check**: configure o probe de liveness/readiness para `GET /health`.
- **Configuração**: passe `CHURN_THRESHOLD` (e, se necessário, os paths) como
  variáveis de ambiente do serviço.
- **Recursos**: inferência em CPU; ~512 MB–1 GB de memória são suficientes.

> Os artefatos (`models/`) são copiados **para dentro** da imagem, então o
> container é autossuficiente e não depende de volume externo.
