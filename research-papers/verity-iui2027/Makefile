.PHONY: setup lint test check run

# Load .env when present, so the LLM settings reach the app
RUN := uv run $(if $(wildcard .env),--env-file .env)

setup:
	uv sync --locked --all-groups
	uv run pre-commit install

lint:
	uv run pre-commit run --all-files

test:
	uv run pytest

check: lint test

run:
	$(RUN) python run_verity_web.py
