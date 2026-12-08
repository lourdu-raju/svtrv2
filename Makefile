.PHONY: install install-dev lint format test test-fast info clean

PYTHON ?= python3

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,export]"

lint:
	ruff check src tests tools
	ruff format --check src tests tools

format:
	ruff check --fix src tests tools
	ruff format src tests tools

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

test-fast:
	PYTHONPATH=src $(PYTHON) -m pytest -q -k "not onnx and not engine"

info:
	PYTHONPATH=src $(PYTHON) -m svtrv2 info --model base

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
