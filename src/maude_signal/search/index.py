"""Build the similar-event search index over every cleaned report.

    python -m maude_signal.search.index        # needs `make data`; writes data/search/

Many MAUDE reports repeat a narrative word for word, so each distinct text is embedded
once (a "document") and every report points to its document. Narratives that differ only
in numbers or redaction markers (two devices in one event, a form letter with a new
reference number) share a `family_id`, so search can show them as one result. Files in
`data/search/`:

    docs.faiss        one vector per document (bge-small-en-v1.5, cosine, 8-bit quantized)
    reports.parquet   one row per report: document id, family id and the fields used for filtering
    index_info.json   model, counts, build time
    shards/           embeddings in pieces, so an interrupted build resumes

This is not the Phase 4 RAG index (`llm.rag`). That one holds train-split reports only and
keeps the model it was scored with. This one covers all reports, since nothing is being
scored here, and uses a better model for short queries (`search.ranking`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval.data import report_text
from ..labeling.split import read_reports
from ..labeling.weak import add_weak_labels

SEARCH_DIR = Path("data") / "search"
SHARD_DOCS = 20_000
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # as bge asks
MAX_TOKENS = 160  # the event description; longer inputs cost time and did not rank better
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


_NUMBERS = re.compile(r"\[REDACTED_B\d\]|\d+")


def family_key(text: str) -> str:
    """The text without numbers, redaction markers, case or spacing."""
    return " ".join(_NUMBERS.sub("#", text).lower().split())


def make_docs(reports: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(one row per report with its `doc_id` and `family_id`, the distinct texts in order)."""
    df = add_weak_labels(reports)
    df["text"] = [report_text(e, m) for e, m in zip(df["event_text"], df["mfr_text"], strict=True)]
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    codes, texts = pd.factorize(df["text"])
    out = df[[*REPORT_COLUMNS, "weak_label"]].copy()
    out["mdr_report_key"] = out["mdr_report_key"].astype(str)
    out.insert(1, "doc_id", codes.astype("int64"))
    families = pd.factorize(pd.Series(texts).map(family_key))[0]
    out.insert(2, "family_id", families[codes].astype("int64"))
    return out, list(texts)


def load_encoder():
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(EMBED_MODEL, device="cpu")
    enc.max_seq_length = MAX_TOKENS
    return enc


def fast_cpu():
    """bfloat16 where the CPU has AMX (2.5x faster, vectors equal to 4 decimals)."""
    flags = Path("/proc/cpuinfo")
    if not flags.exists() or "amx_bf16" not in flags.read_text():
        return contextlib.nullcontext()
    try:
        import torch
    except ImportError:  # the unit tests use small stand-ins for the models
        return contextlib.nullcontext()
    return torch.autocast("cpu", dtype=torch.bfloat16)


def embed_docs(texts: list[str], encoder, shard_dir: Path, log=print) -> np.ndarray:
    """Embed `texts` in shards saved to disk; a shard is reused if its texts are unchanged."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    n_shards = -(-len(texts) // SHARD_DOCS)
    for n in range(n_shards):
        chunk = texts[n * SHARD_DOCS : (n + 1) * SHARD_DOCS]
        digest = hashlib.sha256(
            "\x00".join([EMBED_MODEL, str(MAX_TOKENS), *chunk]).encode()
        ).hexdigest()[:16]
        path = shard_dir / f"{digest}.npy"
        if not path.exists():
            t0 = time.perf_counter()
            with fast_cpu():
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
    return write_index(*make_docs(reports), out_dir, encoder, log)


def write_index(
    rows: pd.DataFrame, texts: list[str], out_dir: Path, encoder=None, log=print
) -> dict:
    """Embed `texts` and write the index files; `rows` point to them by `doc_id`."""
    import faiss

    t0 = time.perf_counter()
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
        "families": int(rows["family_id"].nunique()),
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
