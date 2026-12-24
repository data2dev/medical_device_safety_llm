"""Build the public demo: a static page with precomputed results and in-browser search.

    python -m maude_signal.search.sample_index --data-dir data/sample   # a few minutes
    python demo/build.py --data-dir data/sample --out demo/dist

Everything comes from files committed to the repo, so no key, dataset download or server is
needed. The page is `demo/site/` plus:

    data/site.json     trends, method scores and cited answers
    data/reports.json  one row per sampled report (columns, no text)
    data/texts.bin     gzipped JSON list of the distinct narratives
    data/vectors.bin   one int8 embedding per narrative
    vendor/            transformers.js and its WebAssembly runtime, from npm (versions pinned)

Search runs in the visitor's browser with the same two models as the app: bge-small to embed
the query and a MiniLM cross-encoder to re-order the closest reports.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import tarfile
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import requests

from maude_signal.devices import GROUPS
from maude_signal.eval.harness import load_results
from maude_signal.labeling.scheme import CLASSES
from maude_signal.labeling.weak import REPO_ROOT
from maude_signal.search.engine import MAUDE_URL, RERANK_MODEL
from maude_signal.search.evaluate import QUESTIONS, RETRIEVED, make_client
from maude_signal.search.index import EMBED_MODEL, QUERY_PREFIX
from maude_signal.search.qa import ask
from maude_signal.trends.label import LABELS_PATH
from maude_signal.trends.sample import SAMPLE_PATH
from maude_signal.trends.signals import BASELINE_MONTHS, OUT_DIR, SOURCES, H

SITE = Path(__file__).parent / "site"
NPM = "https://registry.npmjs.org"
TRANSFORMERS_JS = "4.3.2"
ORT_WEB = "1.31.0-dev.20260914-8d85527a0"  # the version transformers.js 4.3.2 depends on
VENDOR = {
    f"{NPM}/@huggingface/transformers/-/transformers-{TRANSFORMERS_JS}.tgz": [
        "package/dist/transformers.min.js",
        "package/LICENSE",
    ],
    f"{NPM}/onnxruntime-web/-/onnxruntime-web-{ORT_WEB}.tgz": [
        "package/dist/ort-wasm-simd-threaded.asyncify.mjs",
        "package/dist/ort-wasm-simd-threaded.asyncify.wasm",
    ],
}
SHORT_NAMES = {
    "minimed600": "MiniMed 600 insulin pumps",
    "bsc_pacemaker": "Boston Scientific pacemakers",
    "abbott_scs": "Abbott spinal cord stimulators",
}
METHOD_NAMES = {
    "llm_zero_shot__gemini-gemini-3.5-flash": ("Zero-shot, Gemini 3.5 Flash", "LLM"),
    "llm_few_shot__gemini-gemini-3.1-flash-lite": ("Few-shot, Gemini 3.1 Flash-Lite", "LLM"),
    "llm_rag__gemini-gemini-3.1-flash-lite": ("RAG, Gemini 3.1 Flash-Lite", "LLM"),
    "llm_zero_shot__gemini-gemini-3.1-flash-lite": ("Zero-shot, Gemini 3.1 Flash-Lite", "LLM"),
    "llm_rag__groq-openai-gpt-oss-120b": ("RAG, gpt-oss-120b", "LLM"),
    "llm_zero_shot__groq-openai-gpt-oss-120b": ("Zero-shot, gpt-oss-120b", "LLM"),
    "llm_zero_shot__ollama-gemma3-4b": ("Zero-shot, gemma3:4b (local)", "LLM"),
    "keyword_rules": ("Keyword rules", "No LLM"),
    "tfidf_logreg": ("TF-IDF + logistic regression", "No LLM"),
    "distilbert": ("DistilBERT, fine-tuned", "No LLM"),
    "problem_codes": ("Reporters' problem codes", "No LLM"),
    "knn_weak_labels": ("Nearest neighbours (retrieval only)", "No LLM"),
}


def results() -> list[dict]:
    rows = []
    for r in sorted(load_results(), key=lambda r: -r["macro_f1"]):
        name, kind = METHOD_NAMES[r["method"]]
        lo, hi = r["macro_f1_ci95"]
        rows.append(
            {
                "name": name,
                "kind": kind,
                "f1": round(r["macro_f1"], 3),
                "low": round(lo, 3),
                "high": round(hi, 3),
                "accuracy": round(r["accuracy"], 3),
                "price": r.get("list_price_per_1000_usd"),
                "invalid": r["invalid_share"],
            }
        )
    return rows


def trends() -> dict:
    summary = json.loads((OUT_DIR / "summary.json").read_text())
    out = {}
    for source, name in SOURCES.items():
        d = pd.read_csv(OUT_DIR / f"series_{source}.csv")
        series: dict = {}
        for (group, label), rows in d.groupby(["group", "label"]):
            cols = ["month", "n", "labeled", "share", "low", "high", "alarm"]
            series.setdefault(group, {})[label] = {c: rows[c].tolist() for c in cols}
        out[source] = {
            "name": name,
            "series": series,
            "recalls": {r["group"]: r for r in summary[source]},
        }
    return out


def answers() -> list[dict]:
    """The fixed question set, answered from the committed cache and citation-checked again."""
    retrieved = {}
    for line in RETRIEVED.read_text().splitlines():
        r = json.loads(line)
        retrieved[r["id"]] = r["reports"]
    client = make_client(offline=True)
    out = []
    for q in json.loads(QUESTIONS.read_text()):
        a = ask(q["question"], retrieved[q["id"]], client)
        out.append(
            {
                "question": q["question"],
                "found": a.found,
                "message": a.message,
                "missing": a.missing,
                "statements": a.dict()["statements"],
                "retrieved": len(retrieved[q["id"]]),
            }
        )
    return out


def write_search_data(data_dir: Path, out: Path) -> dict:
    """Reports, narratives and int8 vectors, in the document order of the sample index."""
    index = faiss.read_index(str(data_dir / "search" / "docs.faiss"))
    rows = pd.read_parquet(data_dir / "search" / "reports.parquet")
    sample = pd.read_parquet(SAMPLE_PATH, columns=["mdr_report_key", "text_id", "text"])
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)[["text_id", "label"]]
    rows = rows.merge(sample, on="mdr_report_key", validate="1:1").merge(labels, on="text_id")
    rows = rows.sort_values(["date_received", "mdr_report_key"], ascending=False)
    texts = rows.drop_duplicates("doc_id").sort_values("doc_id")["text"].tolist()
    if len(texts) != index.ntotal or len(rows) != len(sample):
        raise SystemExit("the sample index does not match llm_runs/trend/; rebuild it")

    vec = index.reconstruct_n(0, index.ntotal)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    scale = 127 / np.abs(vec).max()
    (out / "vectors.bin").write_bytes(np.round(vec * scale).astype("int8").tobytes())
    packed = gzip.compress(json.dumps(texts, ensure_ascii=False).encode(), 9, mtime=0)
    (out / "texts.bin").write_bytes(packed)
    groups, classes = list(GROUPS), [c.id for c in CLASSES]
    cols = {
        "key": rows["mdr_report_key"].tolist(),
        "doc": rows["doc_id"].tolist(),
        "family": rows["family_id"].tolist(),
        "group": [groups.index(g) for g in rows["group"]],
        "date": rows["date_received"].dt.strftime("%Y-%m-%d").tolist(),
        "type": rows["event_type"].fillna("").tolist(),
        "brand": rows["brand_name"].fillna("").str.replace("¿", "").tolist(),
        "model": rows["model_number"].fillna("").tolist(),
        "label": [classes.index(c) if c else -1 for c in rows["label"]],
    }
    (out / "reports.json").write_text(json.dumps(cols, ensure_ascii=False, separators=(",", ":")))
    return {"reports": len(rows), "docs": index.ntotal, "dim": index.d}


def fetch_vendor(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for url, members in VENDOR.items():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
            for m in members:
                (out / Path(m).name).write_bytes(tar.extractfile(m).read())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "sample")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "demo" / "dist")
    a = p.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    shutil.copytree(SITE, a.out)
    (a.out / "data").mkdir()
    search = write_search_data(a.data_dir, a.out / "data")
    site = {
        "groups": [
            {"id": k, "name": SHORT_NAMES[k], "recall": f"{g.recall_date:%Y-%m-%d}"}
            for k, g in GROUPS.items()
        ],
        "classes": [{"id": c.id, "name": c.name, "definition": c.definition} for c in CLASSES],
        "rule": {"baseline_months": BASELINE_MONTHS, "limit": H},
        "report_url": MAUDE_URL,
        "search": {
            **search,
            "query_prefix": QUERY_PREFIX,
            "embed_model": "Xenova/" + EMBED_MODEL.split("/")[1],
            "rerank_model": "Xenova/ms-marco-MiniLM-L-6-v2",
            "rerank_model_app": RERANK_MODEL,
        },
        "trends": trends(),
        "results": results(),
        "answers": answers(),
    }
    (a.out / "data" / "site.json").write_text(json.dumps(site, ensure_ascii=False))
    fetch_vendor(a.out / "vendor")
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())
    print(f"built {a.out}: {search['reports']:,} reports, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
