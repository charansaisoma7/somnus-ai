# SomnusAI - common tasks. Override the interpreter with `make PY=/path/to/python ...`.
PY ?= python
NPM ?= npm
N_SUBJECTS ?= 20
COMPOSE ?= docker compose

.PHONY: help setup setup-web data data-synthetic baseline train ablation export report \
        serve worker web test test-ml test-api test-web lint lint-py lint-web \
        assets readme-assets demo-gif up down logs build clean

help:
	@echo "Setup"
	@echo "  setup           install ml (+train,dev) and backend (+redis,dev) in editable mode"
	@echo "  setup-web       npm ci in frontend/"
	@echo "ML pipeline"
	@echo "  data            download $(N_SUBJECTS) Sleep-EDF subjects and preprocess"
	@echo "  data-synthetic  generate the offline synthetic dataset"
	@echo "  baseline        band-power + LightGBM / logistic regression baseline"
	@echo "  train           train the CNN + BiLSTM sequence model"
	@echo "  ablation        context-length ablation (L = 1,3,5,9,15)"
	@echo "  export          export best model to ONNX + TorchScript"
	@echo "  report          write reports/RESULTS.md"
	@echo "Run locally"
	@echo "  serve           API on :8000 (thread-pool queue, no Redis needed)"
	@echo "  web             Next.js dev server on :3000"
	@echo "Docker"
	@echo "  up / down       full stack (web, api, worker, redis) via docker compose"
	@echo "  build / logs    build images / follow logs"
	@echo "Quality"
	@echo "  test            ml + api + web tests"
	@echo "  lint            ruff, mypy, eslint, tsc"
	@echo "Assets"
	@echo "  assets          regenerate frontend data from reports/ and the demo night"
	@echo "  readme-assets   regenerate README SVGs (banner, hypnogram, typing line)"
	@echo "  demo-gif        record docs/assets/demo.gif (needs the stack running)"

# --- setup ----------------------------------------------------------------------
setup:
	$(PY) -m pip install -e "./ml[train,dev]" -e "./backend[redis,dev]"

setup-web:
	cd frontend && $(NPM) ci

# --- ML pipeline ----------------------------------------------------------------
data:
	$(PY) scripts/download_data.py --n-subjects $(N_SUBJECTS)
	$(PY) scripts/prepare_data.py --source sleep-edf

data-synthetic:
	$(PY) scripts/prepare_data.py --source synthetic

baseline:
	$(PY) -m somnus.baseline --config ml/configs/baseline.yaml

train:
	$(PY) -m somnus.train --config ml/configs/seq_model.yaml

ablation:
	$(PY) -m somnus.ablation --config ml/configs/seq_model.yaml

export:
	$(PY) -m somnus.export --config ml/configs/seq_model.yaml

report:
	$(PY) -m somnus.report

# --- run locally ------------------------------------------------------------------
serve:
	cd backend && $(PY) -m uvicorn app.main:app --reload --port 8000

worker:
	cd backend && SOMNUS_QUEUE_BACKEND=redis $(PY) -m app.worker

web:
	cd frontend && $(NPM) run dev

# --- docker -------------------------------------------------------------------------
up:
	$(COMPOSE) up --build -d
	@echo "web http://localhost:3000   api http://localhost:8000/docs"

down:
	$(COMPOSE) down

build:
	$(COMPOSE) build

logs:
	$(COMPOSE) logs -f

# --- quality ------------------------------------------------------------------------
test: test-ml test-api test-web

test-ml:
	cd ml && $(PY) -m pytest

test-api:
	cd backend && $(PY) -m pytest

test-web:
	cd frontend && $(NPM) test

lint: lint-py lint-web

lint-py:
	$(PY) -m ruff check ml backend scripts
	$(PY) -m ruff format --check ml backend scripts
	cd ml && $(PY) -m mypy somnus
	cd backend && $(PY) -m mypy app

lint-web:
	cd frontend && $(NPM) run lint && $(NPM) run typecheck

# --- assets -------------------------------------------------------------------------
assets:
	$(PY) scripts/export_frontend_assets.py

readme-assets:
	$(PY) scripts/make_readme_assets.py

demo-gif:
	$(PY) scripts/record_demo.py

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache ml/.pytest_cache backend/.pytest_cache \
	       frontend/.next .somnus-work
