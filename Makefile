.PHONY: setup lint type test check

setup:
	uv sync --group train

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy src

test:
	uv run pytest -n 4 --cov=lineguard --cov-report=term-missing --cov-fail-under=85

check: lint type test
