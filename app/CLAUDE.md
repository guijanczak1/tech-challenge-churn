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

## Convenções
- O modelo carregado fica em `app.state.model` (instância de `ChurnModel`).
- Threshold de negócio default = **0.45** (custo mínimo, `models/cost_analysis.csv`).
- Usar `logging` (nunca `print`). Rodar `ruff check app/` antes de commitar.
- `model_persistence` warnings de versão do sklearn ao despicklar são esperados.
