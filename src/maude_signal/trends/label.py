"""Label the trend sample with the best Phase 4 method (few-shot, Gemini 3.1 Flash-Lite).

    python -m maude_signal.trends.label [--max-requests 400]   # needs GEMINI_API_KEY
    python -m maude_signal.trends.label --offline              # rebuild labels.csv from cache
    python -m maude_signal.trends.label --asof                 # the texts `trends.asof` cut

Same prompt version, model, parameters and batch size as the gold-set run, so the gold-set
score describes these labels too. Responses are cached in `llm_runs/trend/cache/`; a run
stops at `--max-requests` new requests or when the free daily quota runs out, and the next
run carries on. The model sometimes leaves out the confidence for a whole request; those
labels are kept, since the trend view does not use the confidence.
`llm_runs/trend/labels.csv` has one row per labeled narrative and `progress.json` says how
far we are.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator

import pandas as pd
import requests

from ..llm import prompts
from ..llm.__main__ import load_plan
from ..llm.client import ChatClient, QuotaExhausted, load_dotenv
from ..llm.schema import evidence_in_text, parse_batch
from .asof import ASOF_DIR, ASOF_SAMPLE_PATH
from .sample import SAMPLE_PATH, TREND_DIR, to_label

METHOD = "few_shot"
MODEL = "gemini/gemini-3.1-flash-lite"
LABELS_PATH = TREND_DIR / "labels.csv"
PROGRESS_PATH = TREND_DIR / "progress.json"


def make_batches(sample: pd.DataFrame, batching: dict) -> Iterator[tuple[int, prompts.Batch]]:
    """(round, batch) in labeling order. Batches never span rounds."""
    todo = to_label(sample)
    for rnd, df in todo.groupby("round", sort=True):
        for b in prompts.pack_batches(df, METHOD, **batching):
            yield int(rnd), b


def run(
    sample: pd.DataFrame, client: ChatClient, batching: dict, max_requests: int, log=print
) -> tuple[pd.DataFrame, dict]:
    by_key = to_label(sample).set_index("mdr_report_key")
    batches = list(make_batches(sample, batching))
    new, stopped, rows, done = 0, "", [], 0
    for i, (rnd, b) in enumerate(batches, 1):
        cached = client.cache.get(client.request_key_for(b.messages)) is not None
        if not cached and (stopped or client.offline or new >= max_requests):
            stopped = stopped or ("offline" if client.offline else "request cap")
            continue
        try:
            rec = client.complete(
                b.messages,
                meta={"method": METHOD, "prompt_version": prompts.PROMPT_VERSION, "round": rnd},
            )
        except QuotaExhausted as e:
            stopped = "daily quota"
            log(f"stopped: {e}")
            continue
        except requests.RequestException as e:  # the API stayed down through every retry
            stopped = "API error"
            log(f"stopped: {e.__class__.__name__}")
            continue
        done += 1
        if not rec["cached"]:
            new += 1
            if new % 20 == 0:
                log(f"  round {rnd}, request {i}/{len(batches)} ({new} new this run)")
        parsed = parse_batch(rec["content"], b.ids, require_confidence=False)
        for rid, key in zip(b.ids, b.keys, strict=True):
            p = parsed[rid]["pred"]
            rows.append(
                {
                    "text_id": by_key.loc[key, "text_id"],
                    "mdr_report_key": key,
                    "round": rnd,
                    "label": p.label if p else "",
                    "confidence": p.confidence if p and p.confidence > 0 else None,
                    "evidence_found": bool(p)
                    and evidence_in_text(p.evidence, by_key.loc[key, "text"]),
                }
            )
    cols = ["text_id", "mdr_report_key", "round", "label", "confidence", "evidence_found"]
    labels = pd.DataFrame(rows, columns=cols)
    progress = {
        "method": f"{METHOD}, prompt {prompts.PROMPT_VERSION}, {client.cfg.name}",
        "requests_done": done,
        "requests": len(batches),
        "reports_covered": int(sample["text_id"].isin(set(labels["text_id"])).sum()),
        "reports_in_sample": len(sample),
        "invalid": int((labels["label"] == "").sum()),
        "stopped": stopped or "complete",
        "new_requests_this_run": new,
    }
    return labels, progress


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-requests", type=int, default=400)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--asof", action="store_true", help="label the changed texts in trends.asof")
    a = p.parse_args(argv)
    load_dotenv()
    plan = load_plan()
    out = ASOF_DIR if a.asof else TREND_DIR
    client = ChatClient(plan["model_configs"][MODEL], cache_dir=out / "cache", offline=a.offline)
    sample = pd.read_parquet(ASOF_SAMPLE_PATH if a.asof else SAMPLE_PATH)
    if a.asof:  # unchanged texts keep the label they have
        sample = sample[sample["changed"]].reset_index(drop=True)
    labels, progress = run(sample, client, plan["model_batching"][MODEL], a.max_requests)
    labels.to_csv(out / "labels.csv", index=False)
    if not a.offline:
        (out / "progress.json").write_text(json.dumps(progress, indent=1) + "\n")
    print(json.dumps(progress, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
