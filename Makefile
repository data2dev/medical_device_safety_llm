# Phase 1 entry points. Run `pip install -e ".[dev,notebook]"` first.
PY ?= python
NB := notebooks/01_counts_per_month.ipynb

.PHONY: data data-offline recheck notebook test lint

## Download new or changed months from openFDA, clean, check, rebuild Parquet + DuckDB
data:
	$(PY) -m maude_signal.pipeline

## Rebuild from the raw files already in data/raw (no network)
data-offline:
	$(PY) -m maude_signal.pipeline --offline

## Compare every month's openFDA total and re-download any that changed
recheck:
	$(PY) -m maude_signal.pipeline --recheck

## Re-run the counts notebook against data/maude.duckdb, saving outputs in place
notebook:
	$(PY) scripts/run_notebook.py $(NB)

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .
