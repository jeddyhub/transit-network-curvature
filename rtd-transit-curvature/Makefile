.PHONY: help install test lint synthetic demo rtd clean

help:
	@echo "install    editable install with dev extras"
	@echo "test       run the test suite (no network required)"
	@echo "lint       ruff check"
	@echo "demo       full pipeline on the synthetic feed"
	@echo "rtd        full pipeline on the live RTD GTFS feed"
	@echo "notebook   regenerate the analysis notebook"
	@echo "clean      remove generated artifacts"

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts

synthetic:
	python scripts/make_synthetic_feed.py --out data/synthetic

demo: synthetic
	rtd-curvature build --feed data/synthetic
	rtd-curvature curvature
	rtd-curvature fragility --mode route
	rtd-curvature evaluate --top-k 8

# The real analysis. Requires network access to rtd-denver.com.
rtd:
	rtd-curvature build
	rtd-curvature curvature
	rtd-curvature fragility --mode route --objective fragmentation
	rtd-curvature fragility --mode route --objective efficiency
	rtd-curvature evaluate

notebook:
	python scripts/build_notebook.py

clean:
	rm -rf results/ data/raw/ data/synthetic/ .pytest_cache/
	find . -name __pycache__ -type d -exec rm -rf {} +
