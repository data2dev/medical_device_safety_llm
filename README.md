# medical_device_safety_llm

Sorting FDA medical-device adverse-event reports (openFDA / MAUDE) into failure-mode
categories, comparing keyword rules, classical models, zero-shot LLMs and RAG LLMs on a
hand-labeled test set, then using the labels for similar-event search and trend monitoring.

> **Disclaimer:** this is a research and portfolio project. It is not for clinical,
> regulatory or safety decisions. openFDA data is unvalidated and MAUDE reports alone
> cannot establish that a device caused an event.

**Status:** Phase 1 (data pipeline). Prototype, nothing deployed yet.

**Data and license:** all data comes from the public [openFDA](https://open.fda.gov) API
(public domain, CC0). Code is MIT licensed. The project uses only free tools: GitHub
Actions, Hugging Face, Kaggle, and free LLM tiers (Groq, Gemini free tier, Ollama).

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

## Repo layout

```
src/maude_signal/   package code (openFDA client, scoping, Phase 1 pipeline, SQL views)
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
1. Data pipeline: openFDA → Parquet + DuckDB, de-duplication, data-quality checks (this phase)
2. Label scheme and hand-labeled gold test set
3. Classical baselines (rules, TF-IDF + logistic regression, small transformer)
4. LLM methods (zero-shot, few-shot, RAG) with cost and latency
5. Similar-event search and trend dashboard
6. Ship: Docker, CI regression test, free demo
