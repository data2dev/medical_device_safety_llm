"""Build the similar-event search index over every cleaned report.

    python -m maude_signal.search.index        # needs `make data`; writes data/search/

Many MAUDE reports repeat a narrative word for word, so each distinct text is embedded
once (a "document") and every report points to its document. Files in `data/search/`:

    docs.faiss        one vector per document (all-MiniLM-L6-v2, cosine, 8-bit quantized)
    reports.parquet   one row per report: document id and the fields used for filtering
    index_info.json   model, counts, build time
    shards/           embeddings in pieces, so an interrupted build resumes

Unlike the Phase 4 RAG index (`llm.rag`), which holds train-split reports only, this one
covers all reports: nothing is being scored here, so there is no test set to protect.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval.data import report_text
from ..labeling.split import read_reports
from ..labeling.weak import add_weak_labels
from ..llm.rag import EMBED_MODEL, load_encoder

SEARCH_DIR = Path("data") / "search"
SHARD_DOCS = 20_000
REPORT_COLUMNS = [
    "mdr_report_key",
    "group",
    "date_received",
    "event_type",
    "product_code",
    "brand_name",
    "model_number",
    "in_recall_family",
]


def make_docs(reports: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(one row per report with its `doc_id`, the distinct texts in `doc_id` order)."""
    df = add_weak_labels(reports)
    df["text"] = [report_text(e, m) for e, m in zip(df["event_text"], df["mfr_text"], strict=True)]
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    codes, texts = pd.factorize(df["text"])
    out = df[[*REPORT_COLUMNS, "weak_label"]].copy()
    out["mdr_report_key"] = out["mdr_report_key"].astype(str)
    out.insert(1, "doc_id", codes.astype("int64"))
    return out, list(texts)


def _fast_cpu():
    """bfloat16 where the CPU has AMX (2.5x faster, vectors equal to 4 decimals)."""
    import torch

    flags = Path("/proc/cpuinfo")
    if flags.exists() and "amx_bf16" in flags.read_text():
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def embed_docs(texts: list[str], encoder, shard_dir: Path, log=print) -> np.ndarray:
    """Embed `texts` in shards saved to disk; a shard is reused if its texts are unchanged."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    n_shards = -(-len(texts) // SHARD_DOCS)
    for n in range(n_shards):
        chunk = texts[n * SHARD_DOCS : (n + 1) * SHARD_DOCS]
        digest = hashlib.sha256("\x00".join([EMBED_MODEL, *chunk]).encode()).hexdigest()[:16]
        path = shard_dir / f"{digest}.npy"
        if not path.exists():
            t0 = time.perf_counter()
            with _fast_cpu():
                v = encoder.encode(
                    chunk, batch_size=128, normalize_embeddings=True, convert_to_numpy=True
                )
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, v.astype("float16"))
            tmp.replace(path)
            log(f"  shard {n + 1}/{n_shards}: {time.perf_counter() - t0:.0f}s", flush=True)
        parts.append(np.load(path).astype("float32"))
    v = np.concatenate(parts)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def build(reports: pd.DataFrame, out_dir: Path = SEARCH_DIR, encoder=None, log=print) -> dict:
    import faiss

    t0 = time.perf_counter()
    rows, texts = make_docs(reports)
    log(f"{len(rows):,} reports, {len(texts):,} distinct narratives")
    vec = embed_docs(texts, encoder or load_encoder(), out_dir / "shards", log=log)
    index = faiss.IndexScalarQuantizer(
        vec.shape[1], faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
    )
    index.train(vec)
    index.add(vec)
    faiss.write_index(index, str(out_dir / "docs.faiss"))
    rows.to_parquet(out_dir / "reports.parquet", index=False)
    info = {
        "model": EMBED_MODEL,
        "reports": len(rows),
        "documents": len(texts),
        "dim": int(vec.shape[1]),
        "seconds": round(time.perf_counter() - t0),
    }
    (out_dir / "index_info.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    a = p.parse_args(argv)
    cols = [*REPORT_COLUMNS, "product_problems", "event_text", "mfr_text"]
    print(build(read_reports(a.data_dir, cols), a.data_dir / "search"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
