.DEFAULT_GOAL := all

install:
	pip install -U pip wheel
	pip install -e "."

.PHONY: install-dev
install-dev:
	pip install -U pip wheel
	pip install -e ".[dev]"
	python -m pre-commit install
	python -m pre-commit autoupdate
	crawl4ai-setup


.PHONY: lint
lint:
	python -m ruff check
	python -m ruff format --check

.PHONY: fmt
fmt:
	python -m ruff check --fix
	python -m ruff format


.PHONY: clean
clean:
	rm -rf `find . -name __pycache__`
	rm -rf output/
	rm -rf .ruff_cache/
	rm -rf *.egg-info
