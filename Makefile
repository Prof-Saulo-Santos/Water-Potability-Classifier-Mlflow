
.PHONY: install test lint clean

install:
	poetry install

test:
	poetry run pytest

lint:
	poetry run ruff check .
	poetry run ruff format . --check

format:
	poetry run ruff format .

clean:
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf __pycache__
	rm -rf mlruns
