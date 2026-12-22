.PHONY: help install run test check

PYTHON ?= .venv/bin/python
ARGS ?= --help
PYTEST_ARGS ?=

help:
	@echo "Code Intelligence Platform | Local Development"
	@echo "  make install   Install runtime and test dependencies"
	@echo "  make run       Show CLI help or pass CLI arguments with ARGS"
	@echo "  make test      Run pytest with a dummy API key"
	@echo "  make check     Run the local test suite"

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) main.py $(ARGS)

test:
	OPENAI_API_KEY=local-test-key $(PYTHON) -m pytest $(PYTEST_ARGS)

check: test
