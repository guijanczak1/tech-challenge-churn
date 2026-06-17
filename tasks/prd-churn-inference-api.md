# PRD: API de Inferência de Churn (FastAPI) — Etapa 3 / Backend

## 1. Introduction/Overview

A operadora de telecom precisa expor o modelo de churn já treinado (uma rede
neural MLP em PyTorch) como um serviço de inferência consultável em tempo real.
Os artefatos de modelagem já existem em `models/`:

- `models/mlp_weights.pt` — **`state_dict`** da MLP treinada (PyTorch),
  arquitetura `input_dim=232 → 128 → 64 → 32 → 1`, confirmado por inspeção.
- `models/preprocessor.pkl` — `ColumnTransformer` do scikit-learn (salvo com
  **joblib**, não pickle puro) que faz imputação, escalonamento (numéricas) e
  one-hot encoding (categóricas); entrada de **19 features raw**, saída de **232
  colunas**.

Esta feature entrega o **backend de inferência (Etapa 3 do Tech Challenge)**: uma
API FastAPI que carrega esses artefatos uma única vez no startup, valida os dados
de um cliente, aplica o pré-processamento, roda a MLP e devolve a probabilidade de
churn e o rótulo (`churn` / `not churn`), usando o **threshold de negócio ótimo
(0.45)** derivado da análise de custo — e não o 0.5 padrão.

O foco é qualidade de engenharia: schemas Pydantic, logging estruturado,
middleware de latência, testes automatizados (pytest + pandera), lint sem erros
(ruff) e alvos de Makefile. Deploy em nuvem entra como bônus via Dockerfile +
documentação genérica (sem amarrar a um provider).

**Restrição central:** não alterar o código de modelagem em `src/data`,
`src/models`, `src/features`. A API apenas **consome** os artefatos e pode
**reusar** classes existentes (ex.: a classe `MLP` de `src/models/mlp_torch.py`)
sem modificá-las.

## 2. Goals

- Servir o modelo MLP de churn via FastAPI com endpoints `GET /health` e
  `POST /predict`.
- Carregar `mlp_weights.pt` e `preprocessor.pkl` **uma única vez no startup** e
  reutilizá-los em todas as requisições.
- Validar entrada e saída com **schemas Pydantic**; aceitar **1 cliente ou um lote
  (lista) de clientes** numa mesma requisição.
- Aplicar o **threshold de negócio configurável (default 0.45)** vindo da análise
  de custo em `models/cost_analysis.csv`.
- Ter **logging estruturado** (sem `print()`) e **middleware de latência** medindo
  o tempo de cada request.
- Entregar **testes pytest** (smoke test, schema com pandera, teste de API) e
  **Makefile** (`lint`, `test`, `run`) com **ruff sem erros**.
- (Bônus) Preparar deploy em nuvem com **Dockerfile + documentação**.

## 3. User Stories

### US-001: Estrutura da aplicação FastAPI e carregamento de artefatos no startup
**Description:** As a desenvolvedor backend, I want uma aplicação FastAPI que carregue
o preprocessor e a MLP uma única vez no startup so that toda requisição reuse os
artefatos sem custo de I/O repetido.

**Acceptance Criteria:**
- [ ] Criado pacote `app/` (ex.: `app/main.py`, `app/model.py`, `app/schemas.py`,
      `app/config.py`, `app/logging_config.py`) sem tocar em `src/data`,
      `src/models`, `src/features`.
- [ ] Os artefatos são carregados via lifespan/startup handler do FastAPI e
      guardados em estado da aplicação (não recarregados por request).
- [ ] `preprocessor.pkl` é desserializado com **`joblib.load`** (confirmado: falha
      com `pickle.load` puro).
- [ ] `mlp_weights.pt` é carregado com `torch.load(..., map_location="cpu")` e é um
      **`state_dict`** (confirmado): reconstruir `MLP` de `src/models/mlp_torch.py`
      com `MLP_HIDDEN_DIMS`/`MLP_DROPOUT` de `src/config/settings.py` e
      `load_state_dict(...)`.
- [ ] `input_dim` da MLP é inferido da largura de saída do preprocessor (não
      hardcoded) — ex.: `len(preprocessor.get_feature_names_out())` (= 232).
- [ ] A MLP é colocada em modo `eval()` e a inferência roda sob `torch.no_grad()`.
- [ ] Se um artefato faltar/falhar ao carregar, o startup falha com erro claro e
      logado.
- [ ] `ruff check` passa sem erros.

### US-002: Schema Pydantic de entrada (cliente único + lote) com validação contra o preprocessor
**Description:** As a consumidor da API, I want enviar as features de um cliente (ou
de vários) e receber erro claro quando faltar/sobrar feature so that eu confie que
a predição usou os dados corretos.

**Acceptance Criteria:**
- [ ] Schema Pydantic aceita um dict de features do cliente (abordagem flexível:
      `dict[str, float | int | str | None]`), permitindo as **19 colunas raw** do
      Telco (ver tabela em Design Considerations).
- [ ] O endpoint aceita **um cliente** ou **uma lista de clientes** no mesmo
      `POST /predict` (ex.: campo `customers: list[Customer]`, ou união
      single/lista), com **limite máximo de 1000 clientes por request** (retorna
      `422` acima disso).
- [ ] As colunas esperadas são derivadas do preprocessor carregado
      (`preprocessor.feature_names_in_`); requests com colunas faltando retornam
      `422`/`400` com mensagem listando o que faltou.
- [ ] **Colunas extras desconhecidas são ignoradas** (com warning logado); a
      construção do DataFrame seleciona apenas `feature_names_in_` na ordem certa.
- [ ] **Tipos preservados conforme o preprocessor espera:** `Tenure Months` e
      `Total Charges` numéricos; **todas as demais 17 features como string**,
      incluindo `Monthly Charges` (string com vírgula decimal, ex. `"19,85"`) — ver
      Technical Considerations sobre essa peculiaridade.
- [ ] Schema de exemplo (`Config.json_schema_extra` / `examples`) preenchido com um
      cliente válido para aparecer no Swagger `/docs`.
- [ ] `ruff check` passa sem erros.

### US-003: Endpoint POST /predict com pré-processamento, MLP e threshold de negócio
**Description:** As a área de negócio, I want enviar os dados de um cliente e receber
a probabilidade de churn e o rótulo so that eu possa priorizar ações de retenção.

**Acceptance Criteria:**
- [ ] `POST /predict` monta um `pandas.DataFrame` a partir do payload, com as
      colunas na ordem/nomes esperados pelo preprocessor.
- [ ] Aplica `preprocessor.transform(...)`, roda a MLP e aplica `sigmoid` para
      obter a probabilidade.
- [ ] O rótulo é `prob >= threshold` (default 0.45), não 0.5.
- [ ] Resposta Pydantic contém, por cliente: `churn_probability` (float 0–1),
      `churn_label` (**boolean**: `true` = churn) e `threshold` usado.
- [ ] Para lote, a resposta é uma lista alinhada à ordem da entrada.
- [ ] Erros de transform/inferência retornam 4xx/5xx apropriados com log
      estruturado (sem vazar stack trace cru no corpo).
- [ ] `ruff check` passa sem erros.

### US-004: Endpoint GET /health
**Description:** As a operador/orquestrador, I want um health check so that eu saiba se
o serviço subiu e os artefatos estão carregados.

**Acceptance Criteria:**
- [ ] `GET /health` retorna `200` com JSON ex.: `{"status": "ok", "model_loaded":
      true, "threshold": 0.45}`.
- [ ] Reflete se os artefatos foram carregados com sucesso no startup.
- [ ] Não executa inferência nem depende de payload.
- [ ] `ruff check` passa sem erros.

### US-005: Threshold de negócio configurável
**Description:** As a desenvolvedor, I want o threshold configurável so that possa
ajustá-lo sem alterar código, mantendo o default ótimo de custo.

**Acceptance Criteria:**
- [ ] Threshold default = `0.45` (mínimo custo total em `models/cost_analysis.csv`).
- [ ] Configurável via variável de ambiente (ex.: `CHURN_THRESHOLD`) usando
      pydantic-settings / `python-dotenv` (já nas deps).
- [ ] Valor efetivo aparece em `/health` e no campo `threshold` da resposta de
      `/predict`.
- [ ] Validação: rejeita valores fora de `[0, 1]` no startup com erro claro.
- [ ] `ruff check` passa sem erros.

### US-006: Logging estruturado e middleware de latência
**Description:** As a operador, I want logs estruturados e a latência de cada request
so that eu possa observar e diagnosticar o serviço.

**Acceptance Criteria:**
- [ ] Logging configurado via `logging` (sem nenhum `print()` no código da API).
- [ ] Logs em formato estruturado (ex.: JSON ou key=value com timestamp, nível,
      logger, mensagem).
- [ ] Middleware mede a duração de cada request e loga método, rota, status e
      `latency_ms`.
- [ ] A latência também é exposta no header de resposta (ex.:
      `X-Process-Time-ms`).
- [ ] `ruff check` passa sem erros.

### US-007: Testes pytest (smoke, schema/pandera, API)
**Description:** As a desenvolvedor, I want testes automatizados so that a API seja
verificável e não quebre silenciosamente.

**Acceptance Criteria:**
- [ ] **Smoke test:** carrega artefatos e roda uma predição end-to-end num cliente
      de exemplo, garantindo probabilidade em `[0,1]` e label coerente.
- [ ] **Schema test (pandera):** valida o DataFrame de features de entrada contra um
      `pandera.DataFrameSchema` (tipos/colunas esperadas).
- [ ] **API test:** usa `httpx`/`TestClient` para testar `GET /health` (200) e
      `POST /predict` com payload válido (200 + corpo no schema) e inválido (4xx).
- [ ] Testes ficam em `tests/` e rodam com `pytest` (config já em
      `pyproject.toml`).
- [ ] Todos os testes passam localmente.

### US-008: Makefile com alvos lint, test, run
**Description:** As a desenvolvedor, I want comandos padronizados so that lint, testes
e execução sejam reproduzíveis.

**Acceptance Criteria:**
- [ ] `make lint` roda `ruff check` (e idealmente `ruff format --check`) e termina
      com exit 0.
- [ ] `make test` roda `pytest` e termina com exit 0.
- [ ] `make run` sobe a API com uvicorn (ex.: `uvicorn app.main:app --reload`).
- [ ] Alvos documentados (comentários ou `make help`).

### US-009 (Bônus): Dockerfile e documentação de deploy
**Description:** As a time, I want empacotar a API num container so that ela possa ser
publicada em qualquer nuvem com endpoint público.

**Acceptance Criteria:**
- [ ] `Dockerfile` constrói a imagem (Python 3.10+, instala deps do
      `pyproject.toml`, copia `app/`, `src/` e `models/`) e roda uvicorn.
- [ ] Container builda e responde em `/health` localmente (`docker run` → `curl`).
- [ ] `.dockerignore` adequado.
- [ ] Seção de deploy no README com passos genéricos (build, push, run) sem amarrar
      a provider específico.

## 4. Functional Requirements

- FR-1: A API deve ser construída com FastAPI e servir o modelo MLP de churn da Telco.
- FR-2: A API deve carregar `models/preprocessor.pkl` e `models/mlp_weights.pt` uma
  única vez no startup e reutilizá-los em todas as requisições.
- FR-3: A API deve expor `GET /health` retornando status do serviço e se o modelo
  está carregado.
- FR-4: A API deve expor `POST /predict` que recebe as features de um cliente (ou
  lista de clientes), aplica o preprocessor, roda a MLP e devolve
  `churn_probability` + `churn_label` (+ `threshold`).
- FR-5: A entrada e a saída devem ser validadas por schemas Pydantic.
- FR-6: `POST /predict` deve aceitar **um cliente único OU um lote (lista)** e
  responder na mesma cardinalidade/ordem.
- FR-7: As colunas esperadas devem ser derivadas do preprocessor carregado;
  requests com colunas faltantes devem retornar erro de validação claro, e colunas
  extras desconhecidas devem ser ignoradas.
- FR-7.1: O modo lote deve aceitar no máximo 1000 clientes por request.
- FR-8: O rótulo de churn deve usar um threshold de negócio configurável, default
  `0.45` (mínimo de custo total conforme `models/cost_analysis.csv`), nunca o 0.5
  fixo.
- FR-9: O threshold deve ser configurável por variável de ambiente e validado em
  `[0,1]`.
- FR-10: A API deve usar logging estruturado, sem nenhum `print()`.
- FR-11: A API deve ter um middleware que meça e logue a latência de cada request e
  a exponha em header de resposta.
- FR-12: O projeto deve incluir testes pytest: smoke test, schema (pandera) e teste
  de API, todos passando.
- FR-13: O projeto deve incluir um Makefile com alvos `lint`, `test` e `run`.
- FR-14: `ruff check` deve passar sem erros em todo o código da API/testes.
- FR-15: O código da API deve apenas consumir/reusar os artefatos e módulos
  existentes, sem modificar `src/data`, `src/models`, `src/features`.
- FR-16 (Bônus): O projeto deve incluir um Dockerfile funcional e documentação de
  deploy genérica para nuvem.

## 5. Non-Goals (Out of Scope)

- Re-treinar, re-calibrar ou alterar o modelo / pré-processador (Etapas 1 e 2).
- Modificar qualquer arquivo em `src/data`, `src/models`, `src/features`.
- Autenticação/autorização, rate limiting ou multi-tenant.
- Persistência de predições, banco de dados ou fila de mensagens.
- UI/frontend de qualquer tipo.
- Monitoramento de drift / dashboards (faz parte da Etapa 4, não da API).
- Provisionar infra real em um provider específico (deploy aqui é só
  Dockerfile + docs).
- Versionamento de múltiplos modelos / A-B testing.

## 6. Design Considerations

- **Contrato `/predict` (exemplo de resposta por cliente):**
  ```json
  { "churn_probability": 0.72, "churn_label": true, "threshold": 0.45 }
  ```
- **Lote:** entrada `{"customers": [ {...}, {...} ]}` → saída
  `{"predictions": [ {...}, {...} ]}` na mesma ordem (máx. 1000).
- **Swagger:** aproveitar `/docs` automático do FastAPI; preencher `examples` no
  schema de entrada com um cliente real do Telco para facilitar testes manuais.
- **Features raw (Telco) — fonte de verdade `preprocessor.feature_names_in_` (19):**

  | Feature | Tipo na API | Valores válidos / formato |
  |---|---|---|
  | `Tenure Months` | número | inteiro ≥ 0 |
  | `Total Charges` | número | float ≥ 0 |
  | `Monthly Charges` | **string** | número com **vírgula** decimal, ex. `"19,85"` |
  | `Gender` | string | `Female`, `Male` |
  | `Senior Citizen` | string | `No`, `Yes` |
  | `Partner` | string | `No`, `Yes` |
  | `Dependents` | string | `No`, `Yes` |
  | `Phone Service` | string | `No`, `Yes` |
  | `Multiple Lines` | string | `No`, `No phone service`, `Yes` |
  | `Internet Service` | string | `DSL`, `Fiber optic`, `No` |
  | `Online Security` | string | `No`, `No internet service`, `Yes` |
  | `Online Backup` | string | `No`, `No internet service`, `Yes` |
  | `Device Protection` | string | `No`, `No internet service`, `Yes` |
  | `Tech Support` | string | `No`, `No internet service`, `Yes` |
  | `Streaming TV` | string | `No`, `No internet service`, `Yes` |
  | `Streaming Movies` | string | `No`, `No internet service`, `Yes` |
  | `Contract` | string | `Month-to-month`, `One year`, `Two year` |
  | `Paperless Billing` | string | `No`, `Yes` |
  | `Payment Method` | string | `Bank transfer (automatic)`, `Credit card (automatic)`, `Electronic check`, `Mailed check` |

  Os nomes das colunas têm **espaços e capitalização exatos** (ex.: `Tenure
  Months`) — o DataFrame enviado ao preprocessor deve usar esses nomes literais.

## 7. Technical Considerations

- **Stack:** Python 3.10+, dependências já em `pyproject.toml` (fastapi, uvicorn,
  pydantic, torch, scikit-learn, pandas, pandera, python-dotenv; dev: pytest,
  httpx, ruff).
- **Reuso da MLP:** importar a classe `MLP` de `src/models/mlp_torch.py` e
  reconstruí-la com `MLP_HIDDEN_DIMS`/`MLP_DROPOUT` de `src/config/settings.py`.
  Isso evita duplicar a arquitetura e respeita a restrição de não alterar `src/`.
- **Formato de `mlp_weights.pt` (confirmado):** é um `state_dict` (`OrderedDict` de
  23 tensores). Reconstruir `MLP(input_dim=232, hidden_dims=(128,64,32),
  dropout=...)` via classe de `src/models/mlp_torch.py` e `load_state_dict(...)`.
- **Carga do preprocessor (confirmado):** usar `joblib.load("models/preprocessor.pkl")`;
  `pickle.load` puro falha (`STACK_GLOBAL requires str`).
- **`input_dim`:** inferir da saída do preprocessor
  (`len(preprocessor.get_feature_names_out())` = 232) para não hardcodar dimensão.
- **⚠️ Peculiaridade de dtype (crítica):** por como os dados foram lidos no treino,
  o preprocessor tratou apenas `Tenure Months` e `Total Charges` como **numéricas**;
  `Monthly Charges` caiu no pipeline **categórico** (OHE), pois seus valores são
  strings com vírgula decimal (ex. `"19,85"`). A API **deve reproduzir isso**:
  enviar `Monthly Charges` como string. O OHE usa `handle_unknown="ignore"`, então
  um `Monthly Charges` nunca visto vira vetor de zeros (degrada suavemente) — isso é
  uma limitação herdada do modelo, não um bug a corrigir na API (restrição: não
  alterar `src/`).
- **Inferência:** `model.eval()` + `torch.no_grad()`; aplicar `torch.sigmoid` ao
  logit de saída (a `MLP` retorna logit, não probabilidade — ver
  `get_predictions` em `src/models/training_mlp.py`).
- **CPU-only:** `map_location="cpu"`; sem dependência de GPU.
- **Config:** centralizar threshold e caminhos de artefato em config baseada em env
  (pydantic-settings ou leitura via `os.environ` + `python-dotenv`).
- **Threshold de negócio:** justificado por `models/cost_analysis.csv` — 0.45 dá
  custo total mínimo (1350), abaixo de 0.5 (1600), dado FN=R$500 e FP=R$50.
- **Estrutura sugerida:** novo pacote `app/` separado de `src/` (modelagem),
  consumindo `src/` apenas como biblioteca.

## 8. Success Metrics

- `GET /health` retorna 200 com `model_loaded: true` após o startup.
- `POST /predict` retorna predição válida (prob em `[0,1]`, label coerente com o
  threshold) para 1 cliente e para lote.
- 100% dos testes pytest (smoke, schema/pandera, API) passando.
- `ruff check` sem erros; `make lint`, `make test`, `make run` funcionando.
- Artefatos carregados uma única vez (sem recarregar por request).
- Latência logada e presente no header de resposta em todas as requisições.
- (Bônus) `docker run` da imagem responde em `/health`.

## 9. Resolved Decisions

- **Formato de `mlp_weights.pt`:** ✅ `state_dict` (OrderedDict, 23 tensores,
  input_dim=232, hidden (128,64,32)). Loader reconstrói a `MLP` e dá
  `load_state_dict`.
- **Carga do preprocessor:** ✅ `joblib.load` (pickle puro falha).
- **Colunas extras desconhecidas:** ✅ **ignoradas** (com warning logado).
- **`churn_label`:** ✅ **boolean** (`true` = churn).
- **Limite de lote:** ✅ **1000 clientes** por request (acima → `422`).
- **`Monthly Charges`:** ✅ enviar como **string com vírgula decimal** (peculiaridade
  do modelo — ver Technical Considerations).

### Remaining (não-bloqueantes)

- Formato preferido de log estruturado: JSON puro vs key=value (ambos atendem
  "sem `print()`"). Sugestão: JSON.
- Validar/normalizar valores categóricos no Pydantic (Enums) vs deixar o OHE com
  `handle_unknown="ignore"` absorver desconhecidos. Sugestão: Enums para os campos
  de baixa cardinalidade; manter `Monthly Charges`/`Total Charges`/`Tenure Months`
  livres.
