# Medical device safety LLM

Sorts FDA medical-device adverse-event reports (openFDA / MAUDE) into 12 failure modes,
comparing rules, classical models and LLMs (zero-shot, few-shot, RAG). It then uses the
labels to search similar events, answer questions with cited quotes, and check whether a
failure mode rose before a recall.

**[Try the live demo](https://data2dev-medical-device-safety-llm.static.hf.space)** (free, runs in your browser)

![Share of insulin pump reports about physical damage, rising before the November 2019 recall](docs/images/early_warning.png)

_Share of each month's reports labeled as physical damage by an LLM, with 95% intervals.
Triangles are alarms from a rule fixed in advance. This is the one recall of three that the
rule flagged early; it missed the other two. The labels here use today's report texts, which
include findings added later. On the text the FDA had at the end of each month, the alarm
comes in August 2019, 82 days before the recall. [Details](#does-the-minimed-warning-hold-up)_

| Method (300 test reports) | Macro-F1 (95% CI) | Accuracy | List price / 1k reports |
|---|---|---|---|
| Zero-shot, Gemini 3.5 Flash | **0.86** (0.81–0.91) | 0.90 | $1.26 |
| Few-shot, Gemini 3.1 Flash-Lite | 0.86 (0.82–0.90) | 0.87 | $0.26 |
| RAG, Gemini 3.1 Flash-Lite | 0.85 (0.79–0.89) | 0.86 | $0.37 |
| RAG, gpt-oss-120b (open weights) | 0.81 (0.75–0.86) | 0.85 | $0.56 |
| Keyword rules, the best method without an LLM | 0.72 (0.64–0.78) | 0.75 | – |
| TF-IDF + logistic regression | 0.60 (0.54–0.66) | 0.65 | – |
| DistilBERT, fine-tuned | 0.58 (0.51–0.63) | 0.62 | – |

We paid $0: every run used a free tier.

**How to read this:** macro-F1 is the average F1 score over the 12 failure modes, so rare ones
count as much as common ones. The top three methods are too close to rank on 300 reports: their
95% intervals overlap almost completely.

[All 12 methods](#llm-methods-phase-4). The test
labels were suggested by an LLM, then reviewed and finalized by one person. This may favor the
LLM rows; see [Limitations](#limitations-of-the-gold-set).

**Data and license:** 432,261 reports from the public [openFDA](https://open.fda.gov) API
(public domain, CC0). Code is MIT licensed.

> **Disclaimer:** this is a research and portfolio project. It is not for clinical,
> regulatory or safety decisions. openFDA data is unvalidated and MAUDE reports alone
> cannot establish that a device caused an event.

**Run the app** (only new questions need a key, a free Gemini one):

```bash
docker compose up --build    # then open http://localhost:8501
```

**Contents:** [Scope](#scope-phase-0) · [Data pipeline](#data-pipeline-phase-1) ·
[Labels](#label-scheme-and-gold-set-phase-2) · [Baselines](#classical-baselines-phase-3) ·
[LLM methods](#llm-methods-phase-4) · [Search and Q&A](#similar-event-search-and-qa-phase-5) ·
[Trends](#trend-view) · [Demo, Docker and CI](#demo-docker-and-ci-phase-6) · [Setup](#setup)

## Scope (Phase 0)

We need device types that each have a **Class I recall** (the most serious FDA recall class)
and thousands of adverse-event reports both before and after it, so a trend monitor can be
checked against a real recall date.

Chosen devices (confirmed 2026-12-19). How the candidates were found (`scripts/scope_devices.py`, full ranked list in
[`docs/scope_report.md`](docs/scope_report.md)):

1. All Class I device recalls initiated 2014–2023 from `device/enforcement` (558 recall events).
2. Product codes for each recall from `device/recall`, joined on the recall event number.
3. MAUDE reports per product code from `device/event`, counted by `date_received` in the
   2 years before and 2 years after the recall initiation date.
4. Kept codes with at least 2,000 reports on each side and at most 3 Class I recalls on the
   code (so there is one clear recall date). This drops general infusion pumps (FRN), which
   have 44 Class I recalls and over a million reports in two years.

Recall dates below are `event_date_initiated` from openFDA `device/recall`, checked on
2026-12-19.

| Device (product code) | Class I recall (event) | Initiated | Failure mode in the recall | Reports 2y before / after |
|---|---|---|---|---|
| Medtronic MiniMed 600-series insulin pumps, 620G/630G/640G/670G (OZO, OZP) | 84430 | 2019-11-21 | Broken or missing reservoir retainer ring, so over- or under-delivery of insulin | OZO 114,248 / 127,544; OZP 80,808 / 139,629 |
| Boston Scientific INGENIO-family pacemakers (LWP; the recalled CRT-Ps sit under NKE) | 88107 | 2021-06-03 | High battery impedance makes the device enter Safety Mode early | 18,428 / 24,891 |
| Abbott Proclaim spinal cord stimulators (LGW) | 92688 | 2023-07-18 | Patients unable to exit MRI mode on the pulse generator | 50,832 / 69,071 |

Alternates: Dexcom G4 receiver missed alarms (MDS, 2016-02-23) and FreeStyle Libre reader
battery swelling (QLG/PZE, 2023-02-13).

**Date range:** for each device, 2 years before to 2 years after its recall
(MiniMed Nov 2017 – Nov 2021, pacemakers Jun 2019 – Jun 2023, SCS Jul 2021 – Jul 2025).

**Caveats:** a product code covers every manufacturer's devices of that type, so counts
include devices that were not recalled; Phase 1 keeps only the recalling manufacturer and flags
the recalled device family by brand and model.
Report counts by receipt date also include late and batch-submitted reports.

## Data pipeline (Phase 1)

`make data` downloads the reports, cleans them, checks them and builds the dataset. It
needs no paid service: openFDA is free, and the data lives in `data/` (git-ignored), the
GitHub Actions cache, or a Hugging Face dataset.

![Reports per month per device group](notebooks/figures/counts_per_month.png)

Built 2026-12-19 (openFDA data last updated 2026-12-09):

| Device group | openFDA query | Raw reports | Clean reports | In recalled family |
|---|---|---|---|---|
| `minimed600` | OZO, OZP; manufacturer Medtronic | 354,403 | 354,092 | 283,905 |
| `bsc_pacemaker` | LWP, NKE; manufacturer Boston Scientific | 29,423 | 29,421 | 17,311 |
| `abbott_scs` | LGW; manufacturer Abbott / St. Jude | 49,745 | 48,748 | 17,760 |
| **Total** | | **433,571** | **432,261** | |

**Steps** (`src/maude_signal/`):

1. **Extract** (`extract.py`). One openFDA `device/event` query per device group per month of
   receipt, paged with openFDA's `search_after` links, so no 25,000-record cap. Each month
   is saved as `data/raw/<group>/<YYYY-MM>.parquet` with the narrative text as served.
   The device groups and their recall dates are in `devices.py`.
2. **Incremental updates.** `data/raw/manifest.json` records each month's openFDA total.
   A re-run skips months that closed more than 120 days ago, re-checks newer ones and
   downloads a month again only when its openFDA total changed. `make recheck` compares
   every month. A second `make data` on the data above made no downloads.
3. **Clean** (`clean.py`):
   - follow-up reports that repeat an earlier narrative keep only the latest version;
   - FOIA redaction markers, including typed variants like `(B)(4.`, `(B)((4)` and
     `(B)(60`, become `[REDACTED_B4]` / `[REDACTED_B6]` (count kept in `n_redactions`);
   - dates become real dates; impossible ones (unparseable, before 1980, in the future,
     or an event after the report was received) become null;
   - reports with no usable narrative (only markers or "NA"/"UNKNOWN") are dropped;
   - duplicates are removed by `mdr_report_key`, then `report_number` (newest version
     kept), then the same event filed twice: same product code, lot, event date and
     identical event text. That last rule removed 995 Abbott reports, mostly pairs with
     consecutive report numbers where two devices from the same lot were in one event.
     It is strict on purpose and misses paraphrased duplicates.
4. **Data-quality checks** (`quality.py`). Every month downloaded and fully saved, row
   floor per group, share of empty narratives at most 10%, share of duplicates at most
   10%, unique report keys, receipt dates inside the window, no month with zero reports,
   no leftover redaction markers. A failure stops the build with a non-zero exit, lists
   every failed check, and leaves the last good dataset in place. All results go to
   `data/processed/quality_report.json`.
5. **Load** (`pipeline.py`, `sql/views.sql`). `data/processed/reports.parquet` plus
   `data/maude.duckdb` with SQL views: `reports`, `monthly_counts`, `report_problems`
   (one row per reporter-assigned problem code) and `monthly_problem_counts`.

```sql
-- duckdb data/maude.duckdb
SELECT "group", month, reports, recall_family_reports FROM monthly_counts LIMIT 5;
```

[`notebooks/01_counts_per_month.ipynb`](notebooks/01_counts_per_month.ipynb) shows the
counts per device per month and the top problem codes before and after each recall.

**What the counts show so far.** The pacemaker series has a spike every three months
(Jan 2020: 1,662 reports against about 200 in the months between), nearly all manufacturer
reports. It looks like a batch filing or processing cadence, not a change in failures; the
cause is not established. The Phase 5 trend test must not mistake it for a signal.

**Run it on GitHub.** The **build-data** workflow (Actions tab, run manually) runs
`make data`, keeps the raw monthly files in the Actions cache, and uploads the dataset as
a run artifact. To also publish it to a free Hugging Face dataset, add a repo secret
`HF_TOKEN` and a repo variable `HF_DATASET_REPO` (e.g. `yourname/maude-signal-data`); the
dataset is created private.

## Label scheme and gold set (Phase 2)

**Classes.** Twelve failure-mode classes, simplified from the IMDRF device-problem codes
(Annex A) and trimmed to what our three device groups report: `battery_power`,
`physical_damage`, `therapy_delivery`, `sensing_readings`, `electrical_lead`,
`wireless_comm`, `software_interface`, `alarm`, `migration_position`, `use_error`,
`patient_event` (harm with no device fault) and `other_unclear`. Each report gets one
primary label, the first device failure in the chain, plus an optional secondary.
Rules, hard cases and an example per class are in
[`labels/LABELING_GUIDE.md`](labels/LABELING_GUIDE.md); the ids live in
`src/maude_signal/labeling/scheme.py`.

**Weak labels.** Every reporter-assigned problem code (320 of them) is mapped to a class in
[`labels/problem_code_map.csv`](labels/problem_code_map.csv). A device fault beats
"patient event" or "unclear"; a report whose codes point to two device faults has no
single weak label. 84.0% of the 432,261 reports get a single weak label
([coverage](labels/weak_label_coverage.md)). They are noisy (some "safety mode" reports
are coded as sensing problems, some damaged retainer rings as patient events), so they
are for training and retrieval only. Every method is scored against hand labels.

**Time split** (frozen in [`labels/split.json`](labels/split.json), by `date_received`).
Per device group, the last 6 calendar months of the window (the last one partial) are **test**, the month
before is an unused **buffer** (so follow-ups of one event rarely land on both sides),
and everything earlier is **train**:

| Device group | Train | Buffer | Test from |  Test |
|---|---:|---:|---|---:|
| `minimed600` | 301,853 | 6,618 | 2021-06-01 | 45,621 |
| `bsc_pacemaker` | 25,997 | 545 | 2023-01-01 | 2,879 |
| `abbott_scs` | 42,094 | 872 | 2025-02-01 | 5,782 |

**Gold sample.** 300 test reports, 100 per device group, stratified by weak label (at
least 5 per stratum where available, the rest proportional), no repeated narrative, with
sampling weights to re-weight metrics to the test population. Subsets of 50 and 100
are marked for an optional repeat pass and an optional second annotator. The labeler sees only the
narrative and device details, never the problem codes.
Files: [`labels/gold_sample.csv`](labels/gold_sample.csv) (what you label) and
`labels/gold_sample_meta.csv` (strata, weights, codes).

**Labeling.** Runs locally and needs no dataset download:

```bash
pip install -e ".[label]"
make label            # opens the labeling app in the browser
```

**The gold set is LLM-assisted, human-reviewed.** An LLM pre-labeled all 300 reports
(suggested class, `sure` / `unsure`, one-line reason; 90 flagged unsure) in
[`labels/prelabels/claude_v1.csv`](labels/prelabels/claude_v1.csv). The app shows the
suggestion beside each report in the `gold` task; the human annotator reads every report
and makes and saves every final label. Suggestions are hidden during the `relabel` and
`second` passes. `make prelabel-agreement` reports how often the final labels kept the
suggestion. Because the suggestions came from an LLM, LLM classifiers scored on this set
may look somewhat better than on fully independent labels; we report that caveat with the
results.

Pick your name and a task (`gold`, `relabel`, `second`). Each save writes
`labels/annotations/<name>_<task>.csv`, so you can stop at any point. A spreadsheet works
too: fill the `label` column of a copy of `gold_sample.csv` and save it as
`labels/annotations/amit_gold.csv`.

When done: `make gold` builds `labels/gold.csv`. To compare a repeat pass, `make agreement`
writes `labels/agreement_relabel.md` (raw agreement, Cohen's kappa with a bootstrap
interval, per-class agreement, confusion table). For a second annotator:
`python -m maude_signal.labeling.agreement labels/annotations/amit_gold.csv labels/annotations/<name>_second.csv`.

Agreement numbers: the final gold labels kept the LLM suggestion for 98.7% of reports
(kappa 0.985, [`labels/agreement_prelabel.md`](labels/agreement_prelabel.md)). Labels
were reviewed by one annotator with LLM assistance; no repeat-labeling pass was done. See
[Limitations](#limitations-of-the-gold-set).

## Classical baselines (Phase 3)

Every method is scored the same way by `src/maude_signal/eval/` against the 300
hand-labeled gold reports (`labels/gold.csv`, built with `make gold`). A method is any
object with a `name` and a `predict(df)` that returns one label per gold report; Phase 4
LLM methods plug in the same way, or write a CSV of `mdr_report_key,label` and run
`python -m maude_signal.eval score <name> <file.csv>`. Missing or invalid outputs count as
wrong and are reported as an invalid share. Each method gets `results/<name>/` with its
predictions, `metrics.json` and a `report.md` (per-class table, per-device-group scores,
confusion matrix); [`results/RESULTS.md`](results/RESULTS.md) is the table across methods.

Metrics: **macro-F1** (mean F1 over the 12 classes, so the rare ones count as much as the
common ones) with a 95% bootstrap interval, per-class F1, accuracy, the share where the
prediction matches the primary *or* secondary gold label, and macro-F1 re-weighted with
the sampling weights (the score on the whole test period instead of the stratified sample).

The methods:

- **Problem codes** (`baselines/codes.py`): no text model. The reporter's own FDA problem
  codes mapped to our classes with the weak-label rule. This is the bar every text method
  has to beat, and one arm of the planned research question.
- **Keyword rules** (`baselines/rules.py`): regex cues per class with negation ("no leak",
  "was not observed", "neither damaged nor corroded"; "did not pass" and "would not
  charge" count as failures, not negations), applied in a priority order that follows
  the guide's "first failure in the chain" rule. Manufacturer boilerplate sentences are
  removed first. Written from the labeling guide and from train-split reports; the gold
  set was not used to write or tune them, and they were scored on it once.
- **TF-IDF + logistic regression** (`baselines/tfidf.py`): word 1–2-grams, class-balanced,
  trained on a class- and group-balanced sample of 53,017 weak-labeled train reports; C
  picked on the last 3 train months against weak labels.
- **DistilBERT** (`scripts/train_transformer.py`): `distilbert-base-uncased` fine-tuned on
  the weak labels (11,685-report balanced sample, first 256 tokens, 2 epochs, best epoch on
  the dev months), on CPU. The script is standalone, so it also runs on a free Kaggle or
  Colab GPU with just `train_weak.parquet` and `gold_sample.csv` uploaded.

Weak-label training data: `make train-data` writes `data/processed/train_weak.parquet`
(303,971 train-split reports with a single weak label, identical narratives dropped).

Results table v1 (300 gold reports; full per-class table in
[`results/RESULTS.md`](results/RESULTS.md)):

| Method | Macro-F1 (95% CI) | Accuracy | Macro-F1 re-weighted | Seconds / 1k reports (CPU) |
|---|---|---|---|---|
| Keyword rules | **0.72** (0.64–0.78) | 0.75 | 0.73 | 7 |
| TF-IDF + logistic regression | 0.60 (0.54–0.66) | 0.65 | 0.58 | 0.2 |
| Problem codes (no text) | 0.59 (0.52–0.64) | 0.63 | 0.58 | – |
| DistilBERT | 0.58 (0.51–0.63) | 0.62 | 0.45 | 57 |

All four cost $0. Per-class F1 ranges widely: `software_interface` is 0.24–0.63 and
`other_unclear` 0.40–0.51 across methods, while `electrical_lead` and `patient_event`
are 0.69–0.89 for all of them.

**What the numbers say so far.**

- **Models trained on weak labels land near the problem codes they learned from.** TF-IDF
  and DistilBERT score about the same as simply reading the codes (their intervals all
  overlap). Both reach 0.80–0.84 macro-F1 against weak labels on the dev months, so they
  learn the codes well; the codes are what limits them. DistilBERT is weakest on the
  insulin pumps (macro-F1 0.46), where the codes themselves agree least with the gold
  labels (0.54). The models pick up the reporters' coding habits, noise included (for
  example pacemaker reports of "battery voltage too low" coded as software problems). Better training labels, not a bigger model, is the lever here, which
  is the case for the LLM methods in Phase 4.
- **The keyword rules are the strongest baseline**, mainly because they follow the
  guide's priority rule (a missing retainer ring is `physical_damage` even when the pump
  then stopped delivering) and read the manufacturer's investigation text. Treat the
  number with care: the gold labels kept the LLM pre-label for 98.7% of reports, and the
  rules were also written with LLM help from the same guide, so they may share its reading
  of the guide (see [Limitations](#limitations-of-the-gold-set)). Rare classes
  have few gold reports (`alarm` has 3), so their F1 swings with one report, and the
  intervals overlap a lot.
- `other_unclear` and `software_interface` are the hardest classes for every method so far.

### Does the TF-IDF score hold up over time?

A time-ordered 5-fold check (`baselines/kfold.py`). Each device group's 42 train months are
cut into six 7-month blocks. Fold 1 trains on block 1 and is scored on block 2, fold 2 trains
on blocks 1–2 and is scored on block 3, and so on, with one unused month in between and C
picked again inside each fold.

**These scores are against the weak labels (the reporters' problem codes), not the 300
hand-labeled reports**, so they are not comparable with the results table above.

| Fold | Train reports | Macro-F1, all groups | `minimed600` | `bsc_pacemaker` | `abbott_scs` |
|---|---:|---|---|---|---|
| 1 | 16,187 | 0.58 | 0.25 | 0.59 | 0.85 |
| 2 | 33,923 | 0.81 | 0.67 | 0.58 | 0.78 |
| 3 | 45,233 | 0.83 | 0.68 | 0.60 | 0.71 |
| 4 | 48,244 | 0.84 | 0.71 | 0.67 | 0.72 |
| 5 | 50,621 | 0.84 | 0.69 | 0.71 | 0.80 |
| **Mean (SD)** | | **0.78 (0.11)** | 0.60 (0.20) | 0.63 (0.06) | 0.77 (0.06) |

- **Folds 2–5 are steady (0.81–0.84); fold 1 is not.** The drop is in the insulin pumps, whose
  problem codes changed in July 2018, just after fold 1's training data ends. "Device Displays
  Incorrect Message", which we map to `software_interface`, went from 1,836 reports in June to
  125 in July and 10 in August, while other codes came into use. The fold 1 model still
  predicts `software_interface` for about half of its insulin-pump test reports.
- **Too little training data does not explain it.** In a one-off check, fold 5 retrained on
  only 14,498 reports still scored 0.82.
- **So a model trained on the codes can break when reporters change how they code.** It would
  need checking against fresh labels, not just retraining on a schedule.
- The scores are on a class- and group-balanced sample of each test block, like the training
  data. On every report in the block the mean is 0.72 (0.53, then 0.74–0.79). Fold tables:
  [`results/tfidf_logreg/kfold.md`](results/tfidf_logreg/kfold.md). Rerun with
  `make tfidf-kfold` (about 6 minutes on 4 CPU cores).

Reproduce: `pip install -e ".[baselines]"`, `make data train-data`, then
`make codes rules tfidf` (seconds to minutes on CPU) and `make transformer`
(`pip install -e ".[transformer]"`, about 1.5 hours on 4 CPU cores), then `make results`.

## LLM methods (Phase 4)

Three ways of asking an LLM for the label, all scored by the same `eval/` module against
the same 300 gold reports, all on free tiers (no paid service):

- **Zero-shot:** the prompt holds the labeling guide's rules, class definitions and hard
  cases ([`prompts/system_v1.md`](src/maude_signal/llm/prompts/system_v1.md), a frozen copy,
  so editing the guide cannot silently change it).
- **Few-shot:** the same prompt plus 16 fixed examples
  ([`prompts/few_shot_v1.json`](src/maude_signal/llm/prompts/few_shot_v1.json)): one per
  class plus four hard cases (battery code read as software, high impedance with a
  confirmed fracture, safety mode with no cause, a generic pump error). All are
  train-split reports, picked and labeled against the guide with LLM help; none is in the
  gold set.
- **RAG:** the zero-shot prompt plus, for each report, the 4 most similar train-split
  reports from the same device group with their weak (problem-code) labels. The 303,971
  weak-labeled train reports are embedded with `all-MiniLM-L6-v2` (sentence-transformers,
  CPU) into a FAISS index (`make neighbours`, about 1.5 hours on 4 cores). The prompt says
  those labels are often wrong and that the guide wins. Each gold report's neighbours are
  stored in `llm_runs/rag_neighbours_v1.jsonl`, so the RAG prompts can be rebuilt without
  the dataset or the index. Retrieval alone (majority weak label of the 4 neighbours, no
  LLM) is in the table as `knn_weak_labels`.

**Output and validation.** The model returns JSON: for each report a class, a short
evidence quote and a confidence from 0 to 1. Each item is validated with pydantic
([`llm/schema.py`](src/maude_signal/llm/schema.py)); a missing item, an unknown class or
unparseable JSON makes that report invalid, and invalid counts as wrong. There is no
repair pass, so the invalid share is what the model really returned. We also check that
the evidence quote really appears in the report.

**Models.** Gemini 3.1 Flash-Lite (Gemini API free tier), gpt-oss-120b (open weights,
served free by Groq), Gemini 3.5 Flash (free tier, 20 requests a day), and gemma3:4b run
locally with Ollama on the GitHub Actions CPU runner. Temperature 0 everywhere.

**Free-tier limits.** Groq's free tier allows about 8,000 tokens a minute, 200,000 a day
and 100 requests a day for gpt-oss-120b; Gemini's allows far more tokens but a few hundred
requests a day (20 for 3.5 Flash). So reports are sent in batches: up to 10 per request,
and at most about 20,000 characters per request on Groq (60,000 on Gemini). The client
paces itself to each model's per-minute limits, waits when the server returns HTTP 429
(using its `retry-after` or "try again in" time), and stops cleanly when a daily quota is
used up. Every response is cached on disk in `llm_runs/cache/` (committed), keyed by a
hash of the whole request, so the next run resumes where the last one stopped, reruns cost
nothing, and `make llm-offline` re-scores every method with no API key. Few-shot was not
run on Groq: its examples leave room for only 1–2 reports per 8,000-token request, about
160 requests and 800,000 tokens, over 4 days of free quota.

**Cost and latency.** We paid $0. The table also gives the **list price**: what the same
tokens would cost on each provider's paid tier (prices in `llm_runs/plan.json`, checked
2026-12-21). Seconds per 1,000 reports is API time; because a request carries several
reports, that is the time per report in a batch, not the wait for one report alone.

**Run it on GitHub.** The **llm-runs** workflow (Actions tab, or a push to a `claude/**`
branch that changes `llm_runs/plan.json`) runs the plan with the repo secrets
`GROQ_API_KEY` and `GEMINI_API_KEY`, then commits the new cached responses and results back
to the branch. The Ollama model runs in a second job beside it, 150 minutes at a time.
Locally: put the keys in `.env` (git-ignored), `pip install -e ".[rag]"`, then
`make neighbours llm` (`make llm-check` shows the request plan without calling anything).

Results table v2 (300 gold reports; run status in `llm_runs/progress/`; full per-class table in [`results/RESULTS.md`](results/RESULTS.md)):

| Method | Macro-F1 (95% CI) | Accuracy | Macro-F1 re-weighted | Invalid | List price / 1k reports | Seconds / 1k reports |
|---|---|---|---|---|---|---|
| Zero-shot, Gemini 3.5 Flash | **0.86** (0.81–0.91) | 0.90 | 0.88 | 0% | $1.26 | 2,450 |
| Few-shot, Gemini 3.1 Flash-Lite | 0.86 (0.82–0.90) | 0.87 | 0.83 | 0% | $0.26 | 341 |
| RAG, Gemini 3.1 Flash-Lite | 0.85 (0.79–0.89) | 0.86 | 0.87 | 0% | $0.37 | 365 |
| Zero-shot, Gemini 3.1 Flash-Lite | 0.81 (0.73–0.86) | 0.85 | 0.82 | 0% | $0.20 | 375 |
| RAG, gpt-oss-120b (Groq) | 0.81 (0.75–0.86) | 0.85 | 0.78 | 0% | $0.56 | 277 |
| Zero-shot, gpt-oss-120b (Groq) | 0.73 (0.66–0.80) | 0.81 | 0.71 | 0% | $0.23 | 160 |
| Keyword rules (Phase 3) | 0.72 (0.64–0.78) | 0.75 | 0.73 | 0% | – | 7.1 |
| TF-IDF + logistic regression | 0.60 (0.54–0.66) | 0.65 | 0.58 | 0% | – | 0.2 |
| Problem codes (no text) | 0.59 (0.52–0.64) | 0.63 | 0.58 | 0% | – | 0.0 |
| DistilBERT | 0.58 (0.51–0.63) | 0.62 | 0.45 | 0% | – | 57 |
| Nearest-neighbour weak labels (retrieval only) | 0.57 (0.50–0.62) | 0.62 | 0.59 | 0% | – | – |
| Zero-shot, gemma3:4b (Ollama, CPU runner) | 0.35 (0.30–0.41) | 0.44 | 0.35 | 9% | $0 (runner time) | 27,816 |

We paid $0 for every row.

**What the numbers say so far.**

- **Every Gemini Flash-Lite method beats the best non-LLM baseline.** Few-shot reaches
  macro-F1 0.86 (0.82–0.90) against 0.72 (0.64–0.78) for the keyword rules, and RAG's
  interval (0.79–0.89) also clears the rules'; zero-shot's (0.73–0.86) overlaps their top
  end. The biggest gains are on the classes every Phase 3 method found hard:
  `software_interface` 0.63 → 0.84–0.86, `electrical_lead` 0.69 → 0.87–0.89, and
  `other_unclear` 0.51 → 0.55–0.63 (still the weakest class).
- **A bigger model gets there without examples.** Gemini 3.5 Flash zero-shot (0.863,
  accuracy 0.90) ties few-shot Flash-Lite (0.862) and is the most accurate run, with
  99.7% of its evidence quotes found in the report and the best `other_unclear` score
  (0.72). It is also the slowest and dearest: about 2.5 seconds per report and $1.26 per
  1,000 reports at list price, against $0.26 for few-shot Flash-Lite, and its free tier
  allows 20 requests a day, so the 30 requests took four days.
- **Few-shot and RAG are close.** 16 fixed examples scored a little higher than 4
  retrieved neighbours carrying noisy weak labels (0.86 against 0.85), but the intervals
  overlap heavily and RAG scores higher re-weighted to the test population (0.87 against
  0.83). Retrieval on its own (majority weak label of the neighbours) scores 0.57, about
  the same as the problem codes those labels come from, so what RAG adds over zero-shot
  probably comes from reading similar reports rather than from their labels. Few-shot is
  clearly better only on `use_error` (0.83 against 0.67–0.70), a class with 13 gold
  reports where one or two examples matter.
- **The open-weight model is a step down, and RAG helps it most.** gpt-oss-120b zero-shot
  (0.73) is level with the keyword rules; with RAG it reaches 0.81 (0.75–0.86), close to
  Gemini zero-shot. Its evidence quotes are found word for word in the report less often
  (77–85%, against 96–98% for Gemini). Groq's 8,000-token request cap leaves room for only
  about 3 reports per RAG request, so the run took 96 requests over three days of free
  quota.
- **A small local model is not enough.** gemma3:4b via Ollama on the 4-core Actions runner
  scores 0.35, returns 9% invalid outputs (mostly evidence quotes over the length limit,
  and reports left out of the answer) and needs about 28 seconds per report. Free, but
  not usable for this task at that size.
- **No invalid outputs from the API models.** All 300 reports got a valid label from
  Gemini and gpt-oss-120b, with JSON mode and the pydantic check.
- **Cost.** At paid-tier list prices these runs would cost $0.20–0.56 per 1,000 reports.

**Error analysis** ([`results/ERROR_ANALYSIS.md`](results/ERROR_ANALYSIS.md)). 30 of the
38 mistakes of few-shot Gemini Flash-Lite, read against the report text: 15 model errors,
9 ambiguous narratives (4 of them reports with two independent problems where the model
picked the gold *secondary* label), 5 gaps in the labeling guide (normal end of battery
life, broken circuit traces, elective explants) and 1 gold label that looks wrong. Most
model errors come from one habit: calling a report `patient_event` when a device problem
is alleged but was not confirmed, which the guide's rule 6 says not to do. That is the
first fix for a prompt v2.

### Limitations of the gold set

- **One annotator, LLM-assisted.** The 300 gold labels were made by one person reviewing
  LLM pre-labels (Claude Opus 5.5), and the final label kept the pre-label for **98.7%** of
  reports (kappa 0.985). There is no second annotator (decided 2026-12-21), so there is
  no inter-annotator agreement and no independent check of the labels.
- **This favours LLM methods.** An LLM classifier that reads the guide the way the
  pre-labeling LLM did will score well partly for that reason. The LLM rows above are
  best read as agreement with an LLM-assisted reference, not as accuracy against
  independent expert labels, and the gap to the non-LLM baselines may be smaller on
  independent labels. The keyword rules were also written with LLM help from the same
  guide.
- **Some gold labels are probably wrong.** The error analysis found one clear case in 30
  sampled mistakes (moisture damage described late in a long report), and 5 cases where
  the guide itself does not decide.
- Labels were reviewed by one annotator with LLM assistance; no repeat-labeling pass was
  done.
- Rare classes have few gold reports
  (`alarm` has 3), so per-class F1 for them moves a lot with one report.

What would fix it: a second annotator on the 100 flagged reports, labeling blind to the
pre-labels (the app already supports this: `second` task), and Cohen's kappa against the
first labels.

Reproduce from the cache (no keys, seconds): `pip install -e .`, then `make llm-offline`.

## Similar-event search and Q&A (Phase 5)

A small app over all 432,261 cleaned reports. Describe an event and it returns the closest
past reports; ask a question and it answers only from the reports it retrieved.

```bash
pip install -e ".[app]"
make data search-index    # dataset (~15 min), then embeddings (~45 min on 4 cores, resumes)
make api                  # FastAPI backend on http://localhost:8000 (docs at /docs)
make app                  # Streamlit app, in a second terminal
```

Search needs no API key. Q&A uses Gemini's free tier: put `GEMINI_API_KEY` in `.env`.

**Search** (`search/index.py`, `search/engine.py`):

1. Filters (device, dates, event type, recalled family, exact phrase) pick the reports that
   may be returned, so a narrow filter still gives the closest matches inside it. The
   exact-phrase filter is there for error codes and model numbers, which embeddings handle
   badly.
2. Each of the 418,038 distinct narratives is embedded once with `bge-small-en-v1.5` into
   an 8-bit FAISS index. The 200 closest to the query are candidates.
3. A small cross-encoder (`ms-marco-MiniLM-L6-v2`) reads the query beside each candidate
   and re-orders them.
4. Narratives that differ only in numbers (two devices in one event, a form letter with a
   new reference number) come back as one result with a count.

How well it ranks: on 12 test descriptions, 72% of the top 10 results match a hand-written
pattern for the right kind of event, against 58% for the embeddings alone
([`ranking.json`](results/search/ranking.json), `python -m maude_signal.search.ranking`).
The patterns miss some wordings, and the setup was chosen on these same queries, so read
this as a comparison and not as an accuracy. The first version used Phase 4's
`all-MiniLM-L6-v2`. It answered "could not take the stimulator out of MRI mode", which is
the recalled SCS failure, with reports of patients who could not *enter* MRI mode; the
current one mostly gets it right (9 of 10). Opposites are still the main weakness: for a
reservoir that "would not lock", most of the top results say it did lock (1 of 10).

Only the first 160 tokens of a narrative are embedded, so a detail that appears only late in
a long report can be missed.

**Cited answers** (`search/qa.py`, prompt [`qa_v1.md`](src/maude_signal/llm/prompts/qa_v1.md)).
The model gets the 8 closest reports and must return, for every statement, the report and a
word-for-word quote. The code then checks each citation: the report must be one that was
retrieved and the quote must appear in it. Citations that fail are removed, a statement
with none left is dropped, and if nothing is left the answer is "Not found in retrieved
reports." This proves the quote is real, not that the statement follows from it, so the
app shows the quote under each sentence.

![A question answered with quotes from cited reports](docs/images/search_app_qa.png)

Check on 22 fixed questions ([full answers](results/qa/report.md), Gemini 3.1 Flash-Lite):

- All 14 questions the reports should answer got a cited answer.
- 7 of 8 questions they cannot answer returned "not found", including one asking what
  insulin dose to take. The eighth, what a replacement pacemaker costs, got a related fact:
  a report of an out-of-pocket cost whose amount is redacted.
- 88 of 96 citations had a real quote. The code removed the other 8, and the 3 statements
  that lost all their support.

The question set is small and the prompt was revised twice after reading the answers, so
this shows how the tool behaves; it is not an accuracy estimate. Re-check it from the
cache with `make qa-check` (no key needed).

**Limits.** Answers describe the few retrieved reports, never how common a problem is.
Report counts are not failure rates.

**Labels for the trend view.** The trend chart needs a failure mode for reports in every
month. Labeling all of them would take months of free quota, so
`trends/sample.py` draws a random 100 reports per device group per month (14,335 in all;
one partial month has only 4) and `trends/label.py` labels them with the best Phase 4 method,
using the same prompt, model and batch size as the gold-set run. It works in rounds of 10
per month, so a partly finished run still covers every month evenly. The **trend-labels**
workflow runs up to 400 requests at a time and resumes from its cache.

### Trend view

The app's **Trends** page shows each failure mode's monthly share of reports, with a 95%
interval, the recall date and an alarm when a share rises.

![Physical damage reports for MiniMed pumps, with alarms and the recall date](docs/images/trends_app.png)

**The rule** (`trends/signals.py`) was committed before any monthly share was computed: a
one-sided CUSUM on monthly shares (allowance 0.5, limit 5) against the first 12 full
months. It uses shares and not counts because reports are filed in batches. The failure
mode that matches each recall was fixed at the same time. The same test runs on the
reporters' own problem codes for all reports, to see whether reading the narratives adds
anything.

**Results** on all 14,335 sampled reports (about 100 per device per month; 41 got no valid
label):

| Recall | Failure mode | LLM labels, first alarm before the recall | Problem codes | Other modes that alarmed before the recall (LLM / codes) |
|---|---|---|---|---|
| MiniMed 600, 2019-11-21 | `physical_damage` | July 2019, 113 days before; [82 on the text available then](#does-the-minimed-warning-hold-up) | none, but [the codes changed](#does-the-minimed-warning-hold-up) | 1 / 1 |
| Boston Scientific pacemakers, 2021-06-03 | `battery_power` | none | none | 0 / 2 |
| Abbott SCS, 2023-07-18 | `software_interface` | none (alarm in the recall month) | none | 3 / 3 |

That is **one early alarm in three recalls**. The lead time counts from the end of the alarm
month.

- **MiniMed:** the share of physical damage reports rose from 36% in the baseline year to
  about 51% from April to July 2019.
- **The lead time is not precise.** The test was also run while labeling was under way, with
  the same rule: it gave 82 days with 4,281 labels and 144 days with 8,515. The alarm came
  before the recall each time, but its month moved.
- **Other modes alarm too:** 4 with the LLM labels and 6 with the codes, so an alarm alone
  does not point to a recall.
- An early alarm is not proof that the problem could have been caught earlier: publicity, a
  change in how reports are filed or chance can raise a share too.
- Three recalls are examples and cannot show that the method works in general.
  `software_interface` also covers much more than being stuck in MRI mode, which can hide
  that signal.

`make trends` rebuilds the results from the committed labels (no key or dataset needed).

#### Does the MiniMed warning hold up?

Two problems turned up after the results above, so we checked both with the same alarm rule
(`trends/sensitivity.py`). **There is still an early alarm, but 113 days was too generous: 82
days is the fair number, and 52 is the cautious one.**

| Physical damage, first alarm before the 2019-11-21 recall | LLM, today's text | LLM, text at the month's end | Problem codes |
|---|---|---|---|
| Rule as fixed in advance | July, 113 days | **August, 82 days** | none |
| Baseline from July 2018, 6 to 12 months long | July to October, 113 to 21 days | September, 52 days (all 7 lengths) | July or August, 113 or 82 days |

- **The LLM read text from the future.** openFDA merges later follow-ups into each report, and
  many hold Medtronic's inspection findings ("missing retainer ring"). 51% of the 2,300 sampled
  reports from before the recall had text added after their month, some of it after the recall.
  `trends/asof.py` cuts each report at what the FDA had received by the end of its month; the
  1,163 changed reports were labeled again with the same model and prompt. The share labeled
  physical damage among them fell from 66% to 37%.
- **The rise is about the recalled part.** In the cut texts, reports that mention the retainer
  or reservoir ring went from 7 a month (of about 100) in the baseline year to 32 in August 2019.
- **The LLM labels did not beat the problem codes.** Reporters changed their codes in July
  2018, inside the baseline year: "Component Missing" went from about 3% of reports to none
  and "Break" from about 6% to under 2%. That made the baseline too noisy for an alarm. With a
  baseline that starts after the change, the codes alarm at least as early as the LLM.
- **Limits.** The July 2018 baselines were chosen after seeing the data. The codes carry no
  dates, so they may also include later corrections. Reports become public some time after the
  FDA receives them, so someone using only public data would have seen the alarm later. The
  other two recalls were not re-labeled this way.

`python -m maude_signal.trends.sensitivity` rebuilds this from the committed labels
([`minimed_sensitivity.json`](results/trends/minimed_sensitivity.json)).

## Demo, Docker and CI (Phase 6)

**Demo.** [The live page](https://data2dev-medical-device-safety-llm.static.hf.space) is a free static Hugging Face Space, so nothing has to
keep running and it costs nothing. It differs from the full app in two ways:

- Search covers the 14,335 reports of the monthly sample, not all 432,261. It runs in the
  visitor's browser with the same two models (compressed), and re-orders the 50 closest
  reports instead of 200. In Python, on this sample, both settings score the same on the 12
  test descriptions (72% of the top 10 match).
- Cited answers are the 22 fixed check questions, precomputed. New questions need the app.

`demo/build.py` builds the page from files in the repo. The **demo** workflow tests it in a
browser, publishes it (repo secret `HF_TOKEN`) and tests the published page. Locally:
`pip install -e ".[app]"`, then `make demo`.

**Docker.** `docker compose up --build` starts the FastAPI backend (port 8000) and the
Streamlit app (port 8501) from one image. The image carries an index over the same
14,335-report sample, so it needs no download. Set `GEMINI_API_KEY` (free) to ask new
questions. For all reports, build the data first with `make data search-index`, then add
`-f docker-compose.yml -f docker-compose.full.yml`. The **docker** workflow builds the image
and checks the API and the app on pull requests that touch them.

**LLM regression test.** CI scores 30 fixed gold reports, covering all 12 classes, for
zero-shot, few-shot and RAG on Gemini 3.1 Flash-Lite. It uses cached responses, so it needs
no key and takes seconds ([`llm/regression.py`](src/maude_signal/llm/regression.py)).

- Responses are cached under a hash of the whole request. Editing a prompt, an example, the
  batching or a model setting makes the test fail until the model has been asked again: 3
  free requests per method, with `make llm-regression-refresh` or the **llm-regression**
  workflow.
- The new answers fail the test if a method gets 3 or more fewer reports right than its
  baseline (25, 26 and 25 of 30), returns an invalid output, or quotes text that is not in the
  report for more than 10% of reports.
- 30 reports catch a large drop, not a small one. Run `make llm` on all 300 before adopting a
  new prompt.

## Repo layout

```
src/maude_signal/   package code (openFDA client, scoping, Phase 1 pipeline, SQL views,
                    labeling/: label scheme, weak labels, split, gold sample, agreement;
                    eval/: gold-set scoring for every method; baselines/: Phase 3 methods;
                    llm/: Phase 4 prompts, client, RAG retrieval, LLM methods;
                    search/ and api.py: Phase 5 search, cited Q&A, backend;
                    trends/: Phase 5 monthly sample and its labels)
llm_runs/           run plan, cached LLM responses, RAG neighbours, regression cases
results/            per-method predictions and metrics, RESULTS.md table
apps/               Streamlit apps: labeling, similar-event search, trends
demo/               static demo page and its build script (Phase 6)
labels/             labeling guide, code map, frozen split, gold sample, annotations
scripts/            command-line entry points
tests/              pytest unit tests (run in GitHub Actions)
notebooks/          exploration notebooks
data/               local data, git-ignored (rebuilt by `make data`)
docs/               scope report and notes
```

## Setup

```bash
pip install -e ".[dev,notebook]"
pre-commit install
make test        # unit tests
make data        # download, clean, check, build data/ (about 15 minutes the first time)
make notebook    # re-run the counts notebook
```

Optional but recommended: get a free openFDA API key at
<https://open.fda.gov/apis/authentication/> and set `OPENFDA_API_KEY` (locally, or as a
GitHub Actions secret). Without a key openFDA allows 1,000 requests a day per IP; a full
first build makes about 600.

Re-run the scoping: `python scripts/scope_devices.py --out docs/scope_report.md`, or run
the **scope-devices** workflow from the Actions tab.

## Roadmap

0. Setup and scoping (done)
1. Data pipeline: openFDA → Parquet + DuckDB, de-duplication, data-quality checks (done)
2. Label scheme and hand-labeled gold test set (done)
3. Classical baselines (rules, TF-IDF + logistic regression, small transformer) (done)
4. LLM methods (zero-shot, few-shot, RAG) with cost and latency (done)
5. Similar-event search, cited Q&A and trend view (done)
6. Docker, LLM regression test in CI, free demo (done)
