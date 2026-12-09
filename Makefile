.PHONY: help install install-dev install-cpu lint format test test-fast info \
        quickstart train eval predict export clean

PYTHON ?= python3
DATA   ?= data
MODEL  ?= base
NAME   ?= run1
CKPT   ?= runs/$(NAME)/best.pth

help:
	@echo "Targets:"
	@echo "  install          pip install -e ."
	@echo "  install-dev      pip install -e '.[dev,export]'"
	@echo "  install-cpu      install PyTorch CPU wheel + dev + export"
	@echo "  lint / format    ruff check / fix on src tests tools"
	@echo "  test / test-fast pytest, optionally skipping heavier suites"
	@echo "  info             svtrv2 info --model \$$MODEL         (MODEL=$(MODEL))"
	@echo "  quickstart       svtrv2 quickstart for \$$DATA \$$MODEL \$$NAME"
	@echo "  train            svtrv2 train --model \$$MODEL --data \$$DATA --name \$$NAME"
	@echo "  eval             svtrv2 eval  --ckpt \$$CKPT --data \$$DATA"
	@echo "  predict          svtrv2 predict --ckpt \$$CKPT --source \$$DATA -o predictions.csv"
	@echo "  export           svtrv2 export --ckpt \$$CKPT --all --output release/"
	@echo "  clean            remove build + cache directories"
	@echo ""
	@echo "Vars override on the command line, e.g. make train MODEL=large NAME=exp7"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,export]"

install-cpu:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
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
	PYTHONPATH=src $(PYTHON) -m svtrv2 info --model $(MODEL)

quickstart:
	PYTHONPATH=src $(PYTHON) -m svtrv2 quickstart --data $(DATA) --model $(MODEL) --name $(NAME)

train:
	PYTHONPATH=src $(PYTHON) -m svtrv2 train --model $(MODEL) --data $(DATA) --name $(NAME)

eval:
	PYTHONPATH=src $(PYTHON) -m svtrv2 eval --ckpt $(CKPT) --data $(DATA)

predict:
	PYTHONPATH=src $(PYTHON) -m svtrv2 predict --ckpt $(CKPT) --source $(DATA) -o predictions.csv

export:
	PYTHONPATH=src $(PYTHON) -m svtrv2 export --ckpt $(CKPT) --all --output release/

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
