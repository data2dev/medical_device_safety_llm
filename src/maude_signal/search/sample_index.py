"""A small search index from the monthly sample that is committed to the repo.

    python -m maude_signal.search.sample_index --data-dir data/sample

Writes the same files as `make data search-index`, for the 14,335 sampled reports of
`trends.sample` instead of all 432,261. It needs no openFDA download and takes a few
minutes, so the Docker image and the public demo are built from it. The sample file has no
reporter problem codes, so `problem_code_label` is empty for these reports.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

from ..trends.sample import SAMPLE_PATH
from .index import REPORT_COLUMNS, family_key, write_index


def sample_docs(sample: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Same output as `index.make_docs`, from the sample's ready-made `text` column."""
    codes, texts = pd.factorize(sample["text"])
    rows = sample[REPORT_COLUMNS].copy()
    rows.insert(1, "doc_id", codes.astype("int64"))
    families = pd.factorize(pd.Series(texts).map(family_key))[0]
    rows.insert(2, "family_id", families[codes].astype("int64"))
    rows["weak_label"] = ""
    return rows, list(texts)


def build(data_dir: Path, sample_path: Path = SAMPLE_PATH, encoder=None, log=print) -> dict:
    sample = pd.read_parquet(sample_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    db = data_dir / "maude.duckdb"
    db.unlink(missing_ok=True)
    narratives = sample[["mdr_report_key", "text"]].rename(columns={"text": "narrative"})
    with duckdb.connect(str(db)) as con:
        con.register("narratives", narratives)
        con.execute("CREATE TABLE reports AS SELECT * FROM narratives")
    rows, texts = sample_docs(sample)
    return write_index(rows, texts, data_dir / "search", encoder, log)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", type=Path, default=Path("data") / "sample")
    a = p.parse_args(argv)
    if (a.data_dir / "raw").exists() or (a.data_dir / "processed").exists():
        p.error(f"{a.data_dir} holds the full dataset; choose another folder for the sample")
    print(build(a.data_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
