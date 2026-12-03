.DEFAULT_GOAL := help

VENV ?= .venv
ifeq ($(OS),Windows_NT)
PYTHON ?= python
VENV_PYTHON := $(VENV)/Scripts/python.exe
else
PYTHON ?= python3.11
VENV_PYTHON := $(VENV)/bin/python
endif

# Resolve the base interpreter before setup, including from an active virtualenv.
SETUP_PYTHON = $(shell "$(PYTHON)" -c "import sys; print(sys._base_executable)")

RATE ?= 100
INPUT ?= stream_sessions.csv
MODEL ?= artifacts/model.joblib
METADATA ?= artifacts/model_metadata.json
OUTPUT_DIR ?= outputs
BENCHMARK_DIR ?= outputs/stream_benchmark
TRAIN_INPUT ?= sessions_train.csv

.PHONY: help setup setup-dev check run benchmark test train

help:
	@echo "make setup       Install locked runtime dependencies in .venv"
	@echo "make setup-dev   Install runtime, testing and notebook dependencies"
	@echo "make run         Replay the stream using the committed model"
	@echo "make benchmark   Replay without artificial delay in a separate output directory"
	@echo "make test        Run tests after make setup-dev"
	@echo "make train       Optional retraining; never required by make run"
	@echo "Overrides: PYTHON, VENV, RATE, INPUT, MODEL, METADATA, OUTPUT_DIR, BENCHMARK_DIR"

setup:
	"$(SETUP_PYTHON)" -c "import sys; assert sys.version_info[:2] == (3, 11), 'Python 3.11 is required'"
	"$(SETUP_PYTHON)" -m venv "$(VENV)"
	"$(VENV_PYTHON)" -m pip install --disable-pip-version-check --upgrade pip==25.3
	"$(VENV_PYTHON)" -m pip install --disable-pip-version-check -r requirements.txt
	"$(VENV_PYTHON)" -m pip check

setup-dev: setup
	"$(VENV_PYTHON)" -m pip install --disable-pip-version-check -r requirements-dev.txt
	"$(VENV_PYTHON)" -m pip check

check:
	"$(VENV_PYTHON)" -c "import sys, numpy, pandas, scipy, sklearn, joblib; assert sys.version_info[:2] == (3, 11), 'Python 3.11 is required'; print('Runtime ready:', sys.version.split()[0], '| scikit-learn:', sklearn.__version__)"

run: check
	"$(VENV_PYTHON)" -m src.replay --input "$(INPUT)" --model "$(MODEL)" --metadata "$(METADATA)" --output-dir "$(OUTPUT_DIR)" --rate "$(RATE)"

benchmark: check
	"$(VENV_PYTHON)" -m src.replay --input "$(INPUT)" --model "$(MODEL)" --metadata "$(METADATA)" --output-dir "$(BENCHMARK_DIR)" --rate 0

test: check
	"$(VENV_PYTHON)" -m pytest -q

train: check
	"$(VENV_PYTHON)" -m src.train --input "$(TRAIN_INPUT)"
