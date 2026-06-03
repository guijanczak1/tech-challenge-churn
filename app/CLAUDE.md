# app/ — Churn Inference API

API FastAPI que **consome** os artefatos em `models/`. NÃO alterar
`src/data`, `src/models`, `src/features` — apenas importar/consumir.

## Artefatos (carregados 1x no startup via `lifespan` em `main.py`)
- `models/preprocessor.pkl`: `ColumnTransformer`. Carregar com `joblib.load`
  (pickle puro pode falhar). Tem `feature_names_in_` (19 cols raw, na ordem)
  e `get_feature_names_out()` (232 cols → `input_dim` da MLP).
- `models/mlp_weights.pt`: é um **state_dict**, não o módulo. Reconstruir
  `src.models.mlp_torch.MLP(input_dim, MLP_HIDDEN_DIMS, MLP_DROPOUT)` (de
  `src.config.settings`), `load_state_dict`, `.eval()`.
- Inferência: `torch.no_grad()` + `torch.sigmoid(logit)`. `input_dim` é
  inferido, nunca hardcoded.

## Colunas raw (`feature_names_in_`, 19)
- Numéricas (grupo "num" do preprocessor): **Tenure Months**, **Total Charges**.
- Categóricas (grupo "cat", 17): todas as demais — incluindo **Monthly Charges**
  (string com vírgula decimal, ex. `'19,85'`).

## Schema de entrada (`app/schemas.py`)
- `Customer`: 19 campos snake_case, cada um com `alias=` o nome raw da coluna
  (com espaços); `populate_by_name=True`, `extra="ignore"` (extras logam
  warning). Numéricos: `tenure_months`, `total_charges`. Os outros 17 são `str`
  (inclusive `monthly_charges`). Campos sem default → faltando vira 422.
- `Customer.to_feature_dict()` → `{raw_col: valor}` em `RAW_FEATURE_COLUMNS`.
  Monte o DataFrame com isso e **reindex por `model.feature_names_in`** antes
  de `transform`/`predict_proba`.
- Lote: `PredictRequest(customers: list[Customer])`, 1..`MAX_BATCH_SIZE`(=1000).

## Endpoint `/predict` (US-004)
- `POST /predict` aceita `Customer | PredictRequest` (union). Um cliente →
  retorna `ChurnPrediction`; lote `{"customers": [...]}` → `PredictResponse`
  (`predictions` alinhado à ordem da entrada).
- Núcleo em `_predict_customers(model, customers)`: monta o DataFrame, reindexa
  por `model.feature_names_in`, chama `predict_proba`, e label = `prob >= threshold`.
- Erros de transform/inferência viram `HTTPException(500)` com mensagem genérica
  (sem stack trace cru) e `logger.exception(...)`.
- O `model_validator` de `Customer` só avisa de colunas extras quando o payload
  tem ao menos 1 campo conhecido (evita warning falso quando a union testa um
  lote como cliente único).

## Logging + latência (US-006)
- `logging_config.configure_logging()` emite **key=value** estruturado:
  `ts="..." level=... logger=... msg=...` (datefmt ISO-8601). Idempotente.
- Middleware `log_request_latency` (`@app.middleware("http")` em `main.py`) mede
  a duração de cada request, loga `method/path/status/latency_ms` e seta o header
  `X-Process-Time-ms` na resposta. Em exceção: loga `request_failed` + relança.

## Convenções
- O modelo carregado fica em `app.state.model` (instância de `ChurnModel`).
- Threshold de negócio default = **0.45** (custo mínimo, `models/cost_analysis.csv`).
- Usar `logging` (nunca `print`). Rodar `ruff check app/` antes de commitar.
- `model_persistence` warnings de versão do sklearn ao despicklar são esperados.
