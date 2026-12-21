"""Retrieval for the RAG method: embed train-split reports, index them, find neighbours.

    python -m maude_signal.llm neighbours        # needs data/processed/train_weak.parquet

Every weak-labeled train-split report (`make train-data`) is embedded with a small
sentence-transformers model and stored in a FAISS inner-product index over normalized
vectors (cosine similarity) in `data/rag/` (git-ignored; Phase 5 reuses it for
similar-event search). For each gold report we keep the k most similar train reports
from the same device group, with their weak labels and a clipped excerpt, in
`llm_runs/rag_neighbours_<version>.jsonl`. That file is committed, so the RAG prompts can
be rebuilt (and the cache hit) without the dataset, the model or the index.

Only train-split reports are retrievable, and the train split ends before the gold
reports' test period, so retrieval cannot see a gold report or its follow-ups.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..labeling.weak import REPO_ROOT

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RAG_VERSION = "v1"
NEIGHBOURS_PATH = REPO_ROOT / "llm_runs" / f"rag_neighbours_{RAG_VERSION}.jsonl"
INDEX_DIR = Path("data") / "rag"
KEEP_CHARS = 1500  # excerpt stored per neighbour (the prompt clips further)


def load_encoder(model_name: str = EMBED_MODEL, max_seq_length: int = 256):
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(model_name, device="cpu")
    enc.max_seq_length = max_seq_length
    return enc


def embed(encoder, texts, batch_size: int = 128) -> np.ndarray:
    v = encoder.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return v.astype("float32")


def build_index(train: pd.DataFrame, index_dir: Path = INDEX_DIR, encoder=None) -> dict:
    """Embed `train` (columns mdr_report_key, group, weak_label, text) and save the index."""
    import faiss

    encoder = encoder or load_encoder()
    index_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    vec = embed(encoder, train["text"])
    secs = time.perf_counter() - t0
    index = faiss.IndexFlatIP(vec.shape[1])
    index.add(vec)
    faiss.write_index(index, str(index_dir / "train.faiss"))
    meta = train[["mdr_report_key", "group", "weak_label", "date_received", "text"]].reset_index(
        drop=True
    )
    meta.to_parquet(index_dir / "train_meta.parquet", index=False)
    info = {"model": EMBED_MODEL, "n": len(meta), "dim": int(vec.shape[1]), "embed_seconds": secs}
    (index_dir / "index_info.json").write_text(json.dumps(info, indent=1))
    return info


def load_index(index_dir: Path = INDEX_DIR):
    import faiss

    return faiss.read_index(str(index_dir / "train.faiss")), pd.read_parquet(
        index_dir / "train_meta.parquet"
    )


def neighbours_for(
    queries: pd.DataFrame, index, meta: pd.DataFrame, encoder, k: int = 4, pool: int = 200
) -> dict[str, list[dict]]:
    """k nearest train reports from the same device group for each row of `queries`."""
    qv = embed(encoder, queries["text"], batch_size=64)
    scores, idx = index.search(qv, pool)
    out = {}
    groups = meta["group"].to_numpy()
    for qi, row in enumerate(queries.itertuples(index=False)):
        picked = []
        for s, j in zip(scores[qi], idx[qi], strict=True):
            if j < 0 or groups[j] != row.group:
                continue
            m = meta.iloc[j]
            picked.append(
                {
                    "mdr_report_key": str(m["mdr_report_key"]),
                    "weak_label": m["weak_label"],
                    "score": round(float(s), 4),
                    "text": str(m["text"])[:KEEP_CHARS],
                }
            )
            if len(picked) == k:
                break
        out[str(row.mdr_report_key)] = picked
    return out


def write_neighbours(neigh: dict[str, list[dict]], path: Path = NEIGHBOURS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for key in sorted(neigh):
            f.write(json.dumps({"mdr_report_key": key, "neighbours": neigh[key]}) + "\n")


def read_neighbours(path: Path = NEIGHBOURS_PATH) -> dict[str, list[dict]]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["mdr_report_key"]] = r["neighbours"]
    return out
