.PHONY: help install run test lint format docs-check check demo

PYTHON ?= .venv/bin/python
ARGS ?= --help
PYTEST_ARGS ?=

help:
	@echo "Code Intelligence Platform"
	@echo "  make install     Install the CLI and development dependencies"
	@echo "  make run         Show CLI help or pass CLI arguments with ARGS"
	@echo "  make test        Run the offline test suite"
	@echo "  make lint        Check Python code with Ruff"
	@echo "  make format      Format Python code with Ruff"
	@echo "  make docs-check  Verify internal Markdown links"
	@echo "  make check       Run tests, lint, formatting checks and link checks"
	@echo "  make demo        Run the offline synthetic project demo"

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) main.py $(ARGS)

test:
	$(PYTHON) -m pytest $(PYTEST_ARGS)

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

docs-check:
	$(PYTHON) scripts/check_docs_links.py

check: test lint docs-check
	$(PYTHON) -m ruff format --check .

demo:
	@demo_dir=$$(mktemp -d) || exit 1; \
	trap 'rm -rf "$$demo_dir"' EXIT; \
	$(PYTHON) main.py --offline --top-k 1 --index-file "$$demo_dir/index.json" examples/order_desk "Where are API routes defined?" && \
	$(PYTHON) main.py --offline --resume --top-k 1 --index-file "$$demo_dir/index.json" examples/order_desk "How does the application retrieve a user?"
