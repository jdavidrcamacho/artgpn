.DEFAULT_GOAL := help

POETRY ?= poetry run
PYTHON_DIRS := examples src tests
PACKAGE_DIR := src/artgpn
MPLBACKEND ?= Agg

.PHONY: help install check-format fix-format check-lint check-type \
	check-docstring check-static fix-static run-tests run-examples \
	build-package check-package check-all clean \
	format-check format lint type-check test run-example build check

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "Setup:"
	@echo "  install          Install the project and all optional dependencies"
	@echo ""
	@echo "Code quality:"
	@echo "  check-format     Check Black formatting and import order"
	@echo "  fix-format       Apply Black formatting and sort imports"
	@echo "  check-lint       Run flake8"
	@echo "  check-type       Run mypy on the package and examples"
	@echo "  check-docstring  Check public API docstrings"
	@echo "  check-static     Run all non-mutating static checks"
	@echo "  fix-static       Format code, then run remaining static checks"
	@echo ""
	@echo "Tests and builds:"
	@echo "  run-tests        Run tests with coverage and strict warnings"
	@echo "  run-examples     Run smoke and CoRoT-7 examples"
	@echo "  build-package    Build wheel and source distribution"
	@echo "  check-package    Validate metadata, lock file, and artifacts"
	@echo "  check-all        Run static checks, tests, examples, and package checks"
	@echo "  clean            Remove generated build and test artifacts"

install:
	poetry install --all-extras

check-format:
	$(POETRY) black --check $(PYTHON_DIRS)
	$(POETRY) isort --check-only $(PYTHON_DIRS)

fix-format:
	$(POETRY) black $(PYTHON_DIRS)
	$(POETRY) isort $(PYTHON_DIRS)

check-lint:
	$(POETRY) flake8 $(PYTHON_DIRS) --max-line-length=88 \
		--extend-ignore=E203,E262,E266,W503

check-type:
	$(POETRY) mypy $(PACKAGE_DIR) examples --ignore-missing-imports

check-docstring:
	$(POETRY) pydocstyle $(PACKAGE_DIR) --select=D100,D101,D103,D104

check-static: check-format check-lint check-type check-docstring

fix-static: fix-format
	$(MAKE) check-lint check-type check-docstring

run-tests:
	$(POETRY) pytest --cov=artgpn --cov-report=term-missing -W error

run-examples:
	$(POETRY) python examples/smoke.py
	MPLBACKEND=$(MPLBACKEND) $(POETRY) python \
		examples/CoRoT-7/corot7_multi_output.py

build-package:
	poetry build

check-package: build-package
	poetry check --lock
	$(POETRY) twine check dist/*

check-all: check-static run-tests run-examples check-package

clean:
	$(POETRY) coverage erase
	find src tests examples -type d -name __pycache__ -prune -exec rm -r {} +
	rm -rf .coverage .mypy_cache .pytest_cache build dist

