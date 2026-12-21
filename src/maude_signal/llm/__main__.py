"""Phase 4 LLM methods on the gold set.

    python -m maude_signal.llm run [--only NAME ...] [--offline] [--providers groq,gemini]
    python -m maude_signal.llm neighbours [--k 4]     # RAG neighbours (needs make train-data)
    python -m maude_signal.llm knn                    # retrieval-only baseline, no LLM
    python -m maude_signal.llm models                 # list the models each provider offers
    python -m maude_signal.llm check                  # validate prompts and plan, no API calls
    python -m maude_signal.llm pending                # runs that still need API calls
    python -m maude_signal.llm errors NAME [--n 30]   # sample mistakes for error analysis

`run` reads `llm_runs/plan.json` (models, their free-tier pacing and list prices, and
which method runs on which model). Each run is scored with the eval module when all 300
gold reports have an answer. If a free-tier quota runs out, the run stops, keeps every
finished response in the cache, and the next `run` resumes. `llm_runs/progress/<run>.json`
records where each run stands.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ..eval import RESULTS_DIR, RunInfo, load_gold, results_table, score
from ..labeling.weak import REPO_ROOT
from . import prompts, rag
from .client import (
    CACHE_DIR,
    PROVIDERS,
    CacheMiss,
    ChatClient,
    ModelConfig,
    QuotaExhausted,
    load_dotenv,
)
from .methods import LLMClassifier

PLAN_PATH = REPO_ROOT / "llm_runs" / "plan.json"
PROGRESS_DIR = REPO_ROOT / "llm_runs" / "progress"

DESCRIPTIONS = {
    "zero_shot": "Zero-shot: labeling-guide rules and class definitions in the prompt",
    "few_shot": "Few-shot: the zero-shot prompt plus {n} fixed, hand-picked train-split examples",
    "rag": "RAG: the zero-shot prompt plus, per report, the {k} most similar train-split "
    "reports (all-MiniLM-L6-v2 + FAISS, same device group) with their weak labels",
}


def load_plan(path: Path = PLAN_PATH) -> dict:
    plan = json.loads(path.read_text())
    plan["model_configs"] = {
        name: ModelConfig(
            name=name,
            rpm=m.get("rpm", 10),
            tpm=m.get("tpm", 0),
            params=m.get("params", {}),
            price_per_m=tuple(m["price_per_m"]) if m.get("price_per_m") else None,
            price_source=m.get("price_source", ""),
            timeout=m.get("timeout", 180),
        )
        for name, m in plan["models"].items()
    }
    plan["model_batching"] = {
        name: {**plan.get("batching", {}), **m.get("batching", {})}
        for name, m in plan["models"].items()
    }
    return plan


def list_price(cfg: ModelConfig, stats: dict) -> float | None:
    if not cfg.price_per_m:
        return None
    pin, pout = cfg.price_per_m
    return (stats["prompt_tokens"] * pin + stats["completion_tokens"] * pout) / 1e6


def _write_progress(progress: dict, offline: bool = False) -> None:
    """One small file per run, so parallel workflow jobs never edit the same file."""
    if offline:  # a cache-only re-score says nothing new about the API runs
        return
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name, entry in progress.items():
        path = PROGRESS_DIR / f"{name}.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        if {k: v for k, v in old.items() if k != "updated"} != entry:
            path.write_text(
                json.dumps({**entry, "updated": stamp}, indent=1, sort_keys=True) + "\n"
            )


def cmd_run(a) -> int:
    plan = load_plan(a.plan)
    gold = load_gold()
    neighbours = rag.read_neighbours() if rag.NEIGHBOURS_PATH.exists() else None
    progress: dict[str, dict] = {}
    exhausted: set[str] = set()
    providers = set(a.providers.split(",")) if a.providers else None
    status = 0
    for run_spec in plan["runs"]:
        cfg = plan["model_configs"][run_spec["model"]]
        method = run_spec["method"]
        batching = plan["model_batching"][cfg.name]
        if providers and cfg.provider not in providers:
            continue
        if method == "rag" and neighbours is None:
            print(f"rag on {cfg.name}: skipped, no {rag.NEIGHBOURS_PATH.name} yet")
            continue
        clf = LLMClassifier(
            method,
            ChatClient(cfg, cache_dir=a.cache_dir, offline=a.offline, max_wait=a.max_wait),
            neighbours=neighbours,
            budget_chars=batching.get("budget_chars", 20000),
            max_reports=batching.get("max_reports", 10),
        )
        if a.only and clf.name not in a.only:
            continue
        n_batches = len(clf.batches(gold))
        done = sum(
            clf.client.cache.get(clf.client.request_key_for(b.messages)) is not None
            for b in clf.batches(gold)
        )
        if cfg.name in exhausted:
            print(f"{clf.name}: skipped, {cfg.name} quota used up this run ({done}/{n_batches})")
            progress[clf.name] = {
                "status": "waiting for quota",
                "batches_done": done,
                "batches": n_batches,
            }
            continue
        print(f"{clf.name}: {done}/{n_batches} batches cached")
        try:
            pred = clf.predict(gold)
        except QuotaExhausted as e:
            exhausted.add(cfg.name)
            done = sum(
                clf.client.cache.get(clf.client.request_key_for(b.messages)) is not None
                for b in clf.batches(gold)
            )
            print(f"  stopped: {e}")
            progress[clf.name] = {
                "status": "waiting for quota",
                "batches_done": done,
                "batches": n_batches,
                "note": str(e)[:300],
            }
            _write_progress(progress, a.offline)
            continue
        except CacheMiss as e:
            print(f"  {e}")
            progress[clf.name] = {"status": "not run", "batches_done": done, "batches": n_batches}
            continue
        except (RuntimeError, requests.RequestException) as e:
            print(f"  failed: {e}")
            progress[clf.name] = {
                "status": "error",
                "batches_done": done,
                "batches": n_batches,
                "note": str(e)[:300],
            }
            _write_progress(progress, a.offline)
            status = 1
            continue
        st = clf.stats
        price = list_price(cfg, st)
        n = len(gold)
        desc = DESCRIPTIONS[method].format(
            n=len(prompts.few_shot_examples()),
            k=len(next(iter(neighbours.values()))) if neighbours else 0,
        )
        local = cfg.provider == "ollama"
        info = RunInfo(
            description=f"{desc}. Model {cfg.name}"
            + (f" ({', '.join(st['model_versions'])})" if st["model_versions"] else "")
            + f", temperature 0, prompt {prompts.PROMPT_VERSION}, "
            f"about {st['reports_per_request']:.1f} reports per request.",
            trained_on="none (prompted)"
            if method != "rag"
            else "none (retrieves weak-labeled train reports)",
            cost_usd=0.0,
            seconds=st["api_seconds"],
            hardware="Ollama on a GitHub Actions CPU runner"
            if local
            else f"{cfg.provider} API, free tier",
            extra={
                "llm": {
                    "model": cfg.name,
                    "method": method,
                    "prompt_version": prompts.PROMPT_VERSION,
                    "params": cfg.params,
                    "batching": batching,
                    **st,
                    "list_price_per_m": cfg.price_per_m,
                    "list_price_source": cfg.price_source,
                    "list_price_usd": price,
                },
                "list_price_per_1000_usd": None if price is None else price / n * 1000,
                "invalid_reasons": pred.loc[pred["label"] == "", "invalid_reason"]
                .value_counts()
                .to_dict(),
            },
        )
        m = score(clf.name, pred, gold, info)
        print(
            f"  macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}, "
            f"invalid {m['invalid_share']:.1%}, evidence found {st['evidence_found_share']:.0%}"
        )
        progress[clf.name] = {
            "status": "scored",
            "batches_done": n_batches,
            "batches": n_batches,
            "macro_f1": round(m["macro_f1"], 4),
        }
        _write_progress(progress, a.offline)
    _write_progress(progress, a.offline)
    (RESULTS_DIR / "RESULTS.md").write_text("# Results on the gold set\n\n" + results_table())
    return status


def cmd_neighbours(a) -> int:
    from ..baselines import train_data

    df = train_data.load(a.data_dir)
    index_dir = a.data_dir / "rag"
    if not (index_dir / "train.faiss").exists() or a.rebuild:
        print(f"embedding {len(df):,} train-split reports with {rag.EMBED_MODEL} ...")
        print(rag.build_index(df, index_dir))
    index, meta = rag.load_index(index_dir)
    gold = load_gold()
    neigh = rag.neighbours_for(gold, index, meta, rag.load_encoder(), k=a.k)
    rag.write_neighbours(neigh)
    same = sum(
        n[0]["weak_label"] == lab
        for n, lab in zip((neigh[k] for k in gold["mdr_report_key"]), gold["label"], strict=True)
    )
    print(
        f"wrote {rag.NEIGHBOURS_PATH} ({len(neigh)} gold reports x {a.k} neighbours); "
        f"nearest neighbour's weak label = gold label for {same}/{len(gold)}"
    )
    return 0


def cmd_knn(a) -> int:
    """Retrieval alone, no LLM: majority weak label of the stored RAG neighbours."""
    from collections import Counter

    gold = load_gold()
    neigh = rag.read_neighbours()
    pred = []
    for key in gold["mdr_report_key"]:
        labels = [n["weak_label"] for n in neigh[key]]
        counts = Counter(labels)
        top = max(counts.values())
        pred.append(next(lab for lab in labels if counts[lab] == top))  # ties: nearest
    k = len(next(iter(neigh.values())))
    info = RunInfo(
        description=f"No LLM: majority weak label of the {k} nearest train-split reports "
        f"({rag.EMBED_MODEL.split('/')[-1]} + FAISS, same device group); ties go to the "
        "nearest. What the RAG retrieval alone gives.",
        trained_on="none (retrieves weak-labeled train reports)",
        hardware="CPU",
    )
    m = score("knn_weak_labels", pred, gold, info)
    print(f"knn_weak_labels: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}")
    (RESULTS_DIR / "RESULTS.md").write_text("# Results on the gold set\n\n" + results_table())
    return 0


def cmd_models(a) -> int:
    for prov, p in PROVIDERS.items():
        key = os.environ.get(p["key_env"], "") if p["key_env"] else ""
        if p["key_env"] and not key:
            print(f"{prov}: {p['key_env']} not set")
            continue
        try:
            r = requests.get(
                p["base_url"].rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=30,
            )
            ids = sorted(m.get("id", "") for m in r.json().get("data", []))
            print(f"{prov}: HTTP {r.status_code}, {len(ids)} models")
            for i in ids:
                print(f"  {i}")
        except (requests.RequestException, ValueError) as e:
            print(f"{prov}: {e.__class__.__name__}")
    return 0


def cmd_check(a) -> int:
    problems = prompts.check_prompt()
    plan = load_plan(a.plan)
    gold = load_gold()
    neighbours = rag.read_neighbours() if rag.NEIGHBOURS_PATH.exists() else None
    for r in plan["runs"]:
        if r["model"] not in plan["model_configs"]:
            problems.append(f"run uses unknown model {r['model']}")
        if r["method"] not in prompts.METHODS:
            problems.append(f"unknown method {r['method']}")
        if r["method"] == "rag" and neighbours is None:
            problems.append("rag run but no neighbours file")
    for r in plan["runs"]:
        method = r["method"]
        if method == "rag" and neighbours is None:
            continue
        bs = prompts.pack_batches(gold, method, neighbours, **plan["model_batching"][r["model"]])
        sizes = [sum(len(m["content"]) for m in b.messages) for b in bs]
        print(
            f"{method} on {r['model']}: {len(bs)} requests, "
            f"{sum(len(b.keys) for b in bs)} reports, largest request ~{max(sizes) // 4:,} "
            f"tokens, total ~{sum(sizes) // 4:,} tokens (characters / 4)"
        )
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


def cmd_pending(a) -> int:
    """Print how many planned runs for these providers still have uncached requests."""
    plan = load_plan(a.plan)
    gold = load_gold()
    neighbours = rag.read_neighbours() if rag.NEIGHBOURS_PATH.exists() else None
    providers = set(a.providers.split(",")) if a.providers else None
    pending = 0
    for r in plan["runs"]:
        cfg = plan["model_configs"][r["model"]]
        if providers and cfg.provider not in providers:
            continue
        client = ChatClient(cfg, offline=True)
        bs = prompts.pack_batches(gold, r["method"], neighbours, **plan["model_batching"][cfg.name])
        missing = sum(client.cache.get(client.request_key_for(b.messages)) is None for b in bs)
        print(f"{r['method']} on {cfg.name}: {missing}/{len(bs)} requests not cached")
        pending += missing > 0
    print(f"pending={pending}")
    return 0


def cmd_errors(a) -> int:
    path = RESULTS_DIR / a.name / "predictions.csv"
    df = pd.read_csv(path, dtype={"mdr_report_key": str}, keep_default_na=False)
    wrong = df[df["gold"] != df["pred"]]
    sample = wrong.sample(min(a.n, len(wrong)), random_state=a.seed).sort_values("gold")
    gold = load_gold()[["mdr_report_key", "secondary_label", "unsure", "text"]]
    sample = sample.merge(gold, on="mdr_report_key", how="left")
    sample["error_type"] = ""
    sample["note"] = ""
    out = RESULTS_DIR / a.name / "error_sample.csv"
    sample.to_csv(out, index=False)
    print(f"{len(wrong)} mistakes; wrote {len(sample)} to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--plan", type=Path, default=PLAN_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument(
        "--only", nargs="*", help="run names, e.g. llm_zero_shot__groq-openai-gpt-oss-120b"
    )
    r.add_argument("--providers", default="", help="comma-separated subset: groq,gemini,ollama")
    r.add_argument("--offline", action="store_true", help="cache only, no API calls")
    r.add_argument("--max-wait", type=float, default=900, help="longest 429 wait before stopping")
    r.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    n = sub.add_parser("neighbours")
    n.add_argument("--k", type=int, default=4)
    n.add_argument("--data-dir", type=Path, default=Path("data"))
    n.add_argument("--rebuild", action="store_true")
    sub.add_parser("models")
    sub.add_parser("knn")
    sub.add_parser("check")
    pe = sub.add_parser("pending")
    pe.add_argument("--providers", default="")
    e = sub.add_parser("errors")
    e.add_argument("name")
    e.add_argument("--n", type=int, default=30)
    e.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    load_dotenv()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rc = {
        "run": cmd_run,
        "neighbours": cmd_neighbours,
        "models": cmd_models,
        "check": cmd_check,
        "errors": cmd_errors,
        "pending": cmd_pending,
        "knn": cmd_knn,
    }[a.cmd](a)
    if a.cmd == "run":
        finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"started {started}, finished {finished}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
