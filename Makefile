# Makefile - tech-challenge-churn (API de inferência de churn)
# Alvos padronizados para lint, testes e execução da API.
# Usa o interpretador da .venv quando existir; senão cai no PATH.

VENV ?= .venv
BIN := $(VENV)/bin
RUFF := $(if $(wildcard $(BIN)/ruff),$(BIN)/ruff,ruff)
PYTEST := $(if $(wildcard $(BIN)/pytest),$(BIN)/pytest,pytest)
UVICORN := $(if $(wildcard $(BIN)/uvicorn),$(BIN)/uvicorn,uvicorn)

APP := app.main:app
HOST ?= 0.0.0.0
PORT ?= 8000

.DEFAULT_GOAL := help
.PHONY: help lint format test run

help: ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

lint: ## Roda ruff check + ruff format --check (não altera arquivos)
	$(RUFF) check app/ tests/
	$(RUFF) format --check app/ tests/

format: ## Aplica ruff format e corrige lint automaticamente
	$(RUFF) check --fix app/ tests/
	$(RUFF) format app/ tests/

test: ## Roda a suíte de testes com pytest
	$(PYTEST)

run: ## Sobe a API com uvicorn (HOST/PORT configuráveis)
	$(UVICORN) $(APP) --reload --host $(HOST) --port $(PORT)
