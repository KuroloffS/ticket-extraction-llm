# Shortcuts. On Windows without `make`, copy the command after the target name.
export PYTHONPATH := src
LIMIT ?= 300

.PHONY: help install data baseline eval-api eval-local compare test lint format notebook

help:          ## list commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install:       ## install data + evaluation dependencies
	pip install -r requirements-dev.txt

data:          ## download and prepare the dataset into data/processed
	python -m tickets.prepare --source hf

baseline:      ## majority-class floor
	python -m tickets.evaluate --predictor majority --name majority

eval-api:      ## large API model, prompted (LLM_* settings and prices from .env)
	python -m tickets.evaluate --predictor openai --name api-large --limit $(LIMIT)

eval-local:    ## your GGUF served by `llama-server -m model.gguf --jinja --port 8080`
	python -m tickets.evaluate --predictor openai --base-url http://localhost:8080/v1 --model local \
		--name finetuned-gguf-q4 --limit $(LIMIT)

compare:       ## comparison table of everything in results/
	python -m tickets.evaluate --compare

notebook:      ## regenerate notebooks/finetune_unsloth.ipynb from scripts/build_notebook.py
	python scripts/build_notebook.py

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check --fix .
