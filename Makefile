.PHONY: setup lint type test check

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy src

test:
	uv run pytest --cov=lineguard --cov-report=term-missing

check: lint type test
