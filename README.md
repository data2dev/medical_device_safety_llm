# maude_signal

Sorting FDA medical-device adverse-event reports (openFDA / MAUDE) into failure-mode
categories, comparing keyword rules, classical models, zero-shot LLMs and RAG LLMs on a
hand-labeled test set, then using the labels for similar-event search and trend monitoring.

> **Disclaimer:** this is a research and portfolio project. It is not for clinical,
> regulatory or safety decisions. openFDA data is unvalidated and MAUDE reports alone
> cannot establish that a device caused an event.

**Status:** Phase 0 (setup and scoping). Prototype, nothing deployed yet.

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
include devices that were not recalled; Phase 1 will also filter by manufacturer and brand.
Report counts by receipt date also include late and batch-submitted reports.

## Repo layout

```
src/maude_signal/   package code (openFDA client, scoping)
scripts/            command-line entry points
tests/              pytest unit tests (run in GitHub Actions)
notebooks/          exploration notebooks
data/               local data, git-ignored (rebuilt by the pipeline)
docs/               scope report and notes
```

## Setup

```bash
pip install -e ".[dev]"
pre-commit install
pytest
```

Optional: get a free openFDA API key at <https://open.fda.gov/apis/authentication/> and set
`OPENFDA_API_KEY` (locally, or as a GitHub Actions secret). It raises the rate limit; the
scoping script works without it.

Re-run the scoping: `python scripts/scope_devices.py --out docs/scope_report.md`, or run
the **scope-devices** workflow from the Actions tab.

## Roadmap

0. Setup and scoping (this phase)
1. Data pipeline: openFDA → Parquet + DuckDB, de-duplication, data-quality checks
2. Label scheme and hand-labeled gold test set
3. Classical baselines (rules, TF-IDF + logistic regression, small transformer)
4. LLM methods (zero-shot, few-shot, RAG) with cost and latency
5. Similar-event search and trend dashboard
6. Ship: Docker, CI regression test, free demo
