VENV := .venv
ifeq ($(OS),Windows_NT)
	PYTHON := $(VENV)/Scripts/python.exe
	PIP := $(VENV)/Scripts/pip.exe
	SYS_PYTHON := python
else
	PYTHON := $(VENV)/bin/python
	PIP := $(VENV)/bin/pip
	SYS_PYTHON := python3
endif

.PHONY: setup data train serve test frontend

setup:
	$(SYS_PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) -m src.data

train:
	$(PYTHON) -m src.train

serve:
	$(PYTHON) -m uvicorn src.app:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest -v

frontend:
	npm --prefix frontend install
	npm --prefix frontend run dev
