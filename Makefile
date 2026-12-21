PY ?= python
PKG := ctcspeech
.PHONY: help install test cov lint typecheck serve eval up down build clean

help:
	@echo "install     editable install with dev extra"
	@echo "test        pytest (coverage deliberately NOT in pytest addopts)"
	@echo "cov         coverage report + xml"
	@echo "lint        ruff check src tests"
	@echo "typecheck   mypy (strict)"
	@echo "serve       run the API on :8000 with weight-free backends"
	@echo "eval        offline DER/WER scoring of data/ref against data/hyp"
	@echo "build/up/down  local compose stack (no cloud, no GPU)"
	@echo "clean       remove caches and build artifacts"

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m coverage run -m pytest -q
	$(PY) -m coverage report -m
	$(PY) -m coverage xml -o coverage.xml

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy

# Fake backends so the free local path never touches gated model weights.
serve:
	CCS_MODELS__DIARIZER=fake CCS_MODELS__ASR=fake CCS_MODELS__SUMMARIZER=extractive \
	$(PY) -c "from $(PKG).api import serve; serve()"

eval:
	$(PY) -m $(PKG).eval --ref data/ref --hyp data/hyp --json-out data/scores.json

build:
	docker build --target runtime -t ctcspeech-api:local .

up:
	docker compose up --build api

down:
	docker compose down -v

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage coverage.xml build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
