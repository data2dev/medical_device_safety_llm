# Phase 1 entry points. Run `pip install -e ".[dev,notebook]"` first.
PY ?= python
NB := notebooks/01_counts_per_month.ipynb

.PHONY: data data-offline recheck notebook test lint split split-check gold-sample label gold agreement prelabel-agreement weak-coverage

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

# ---- Phase 2: labels -------------------------------------------------------------------
ANNOTATOR ?= amit

## Freeze the time-based train/buffer/test split to labels/split.json (once)
split:
	$(PY) -m maude_signal.labeling.split freeze

## Check the current data still matches the frozen split
split-check:
	$(PY) -m maude_signal.labeling.split check

## Draw the ~300-report gold sample from the test split (once)
gold-sample:
	$(PY) -m maude_signal.labeling.sample

## Weak-label coverage and any reporter codes missing from labels/problem_code_map.csv
weak-coverage:
	$(PY) scripts/weak_label_coverage.py

## Open the labeling app (pip install -e ".[label]")
label:
	streamlit run apps/label_app.py

## Build labels/gold.csv from labels/annotations/$(ANNOTATOR)_gold.csv
gold:
	$(PY) -m maude_signal.labeling.gold --annotator $(ANNOTATOR)

## Self-consistency: first labels vs the relabel a week later
agreement:
	$(PY) -m maude_signal.labeling.agreement labels/annotations/$(ANNOTATOR)_gold.csv \
		labels/annotations/$(ANNOTATOR)_relabel.csv --out labels/agreement_relabel.md

## How often the final gold labels kept the LLM pre-label
prelabel-agreement:
	$(PY) -m maude_signal.labeling.agreement labels/prelabels/claude_v1.csv \
		labels/annotations/$(ANNOTATOR)_gold.csv --out labels/agreement_prelabel.md
