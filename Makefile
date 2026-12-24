# Phase 1 entry points. Run `pip install -e ".[dev,notebook]"` first.
PY ?= python
NB := notebooks/01_counts_per_month.ipynb

.PHONY: data data-offline recheck notebook test lint split split-check gold-sample label gold agreement prelabel-agreement weak-coverage \
	train-data rules tfidf tfidf-kfold codes transformer results \
	llm llm-offline llm-check llm-pending neighbours knn \
	search-index api app qa-check trend-sample trend-labels trend-codes trends \
	llm-regression llm-regression-refresh sample-index demo docker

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

# ---- Phase 3: classical baselines (pip install -e ".[baselines]") ---------------------------

## Weak-label training data from the train split: data/processed/train_weak.parquet
train-data:
	$(PY) -m maude_signal.baselines.train_data

## Score each baseline on the gold set (results/<method>/)
codes:
	$(PY) -m maude_signal.baselines.codes
rules:
	$(PY) -m maude_signal.baselines.rules
tfidf:
	$(PY) -m maude_signal.baselines.tfidf

## Time-ordered 5-fold check of TF-IDF against the weak labels (needs `make train-data`)
tfidf-kfold:
	$(PY) -m maude_signal.baselines.kfold

## Fine-tune DistilBERT on the weak labels (CPU ~2 h; or run the script on Kaggle/Colab)
transformer:
	$(PY) scripts/train_transformer.py --per-class 1200 --dev-per-class 200 --epochs 2 \
		--out results/distilbert/model_output.csv
	$(PY) -m maude_signal.eval score distilbert results/distilbert/model_output.csv \
		--meta results/distilbert/model_output.json \
		--trained-on "weak labels, train split, balanced sample (11,685 reports)" \
		--description "DistilBERT (distilbert-base-uncased) fine-tuned on weak labels, first 256 tokens, 2 epochs, CPU"

## Rebuild results/RESULTS.md from every results/*/metrics.json
results:
	$(PY) -m maude_signal.eval table

# ---- Phase 4: LLM methods (free tiers; keys in .env or Actions secrets) ------------------

## Run every planned LLM method on the gold set (resumes; cached responses cost nothing)
llm:
	$(PY) -m maude_signal.llm run

## Re-score every LLM method from the committed cache only (no API calls, no keys)
llm-offline:
	$(PY) -m maude_signal.llm run --offline

## Check prompts and the plan, and show request counts and sizes (no API calls)
llm-check:
	$(PY) -m maude_signal.llm check

## Which planned runs still need API calls
llm-pending:
	$(PY) -m maude_signal.llm pending

## Embed train-split reports and store each gold report's RAG neighbours (pip install -e ".[rag]")
neighbours:
	$(PY) -m maude_signal.llm neighbours --k 4

## Retrieval-only baseline: majority weak label of the RAG neighbours
knn:
	$(PY) -m maude_signal.llm knn

# ---- Phase 5: similar-event search, cited Q&A, trend labels (pip install -e ".[app]") -----

## Embed every distinct narrative into data/search/ (needs `make data`; resumes)
search-index:
	$(PY) -m maude_signal.search.index

## Backend on http://localhost:8000 (set GEMINI_API_KEY in .env for Q&A)
api:
	$(PY) -m uvicorn maude_signal.api:app --port 8000

## Search and trend app in the browser (needs `make api` running)
app:
	streamlit run apps/app.py --server.headless false

## Re-check the Q&A question set from the committed cache (no API calls, no keys)
qa-check:
	$(PY) -m maude_signal.search.evaluate answer --offline

## Draw the monthly sample for the trend view (once), then label it (resumes; free quota)
trend-sample:
	$(PY) -m maude_signal.trends.sample
trend-labels:
	$(PY) -m maude_signal.trends.label

## Monthly problem-code counts (needs `make data`), then the trend test on both label sources
trend-codes:
	$(PY) -m maude_signal.trends.signals codes
trends:
	$(PY) -m maude_signal.trends.signals run

# ---- Phase 6: ship ----------------------------------------------------------------------

## Score 30 gold reports from cached LLM responses against the baseline (what CI runs)
llm-regression:
	$(PY) -m maude_signal.llm.regression check

## After a prompt change: ask the model again for those 30 (needs GEMINI_API_KEY)
llm-regression-refresh:
	$(PY) -m maude_signal.llm.regression refresh

## Small search index from the sample in the repo (a few minutes, no download from openFDA)
sample-index:
	$(PY) -m maude_signal.search.sample_index --data-dir data/sample

## Build the public demo page into demo/dist and serve it on http://localhost:8899
demo: sample-index
	$(PY) demo/build.py
	$(PY) -m http.server 8899 --directory demo/dist

## API and app in Docker: http://localhost:8501
docker:
	docker compose up --build
