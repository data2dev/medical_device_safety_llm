"""Draw the reports the best LLM method labels for the trend view.

    python -m maude_signal.trends.sample       # writes llm_runs/trend/sample.parquet

Labeling all 432,000 reports would take months of free quota, so we label a random
sample per device group per month and estimate each month's failure-mode shares from it.

* Simple random sample inside each group and month, from all cleaned reports, so shares are
  unbiased for the month. Nothing about the recall or the problem codes is used.
* Drawn in **rounds** of `PER_ROUND` reports per group-month. Labeling goes round by round,
  so whenever the quota stops us every month has about the same number of labels.
* Reports inside a round are shuffled, so one request mixes groups and months, as in the
  gold-set runs.
* A narrative that repeats word for word is labeled once (`text_id`); every sampled report
  that carries it still counts.

The file is committed, so the labeling can run in GitHub Actions without the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from ..eval.data import report_text
from ..labeling.split import read_reports
from ..labeling.weak import REPO_ROOT

TREND_DIR = REPO_ROOT / "llm_runs" / "trend"
SAMPLE_PATH = TREND_DIR / "sample.parquet"
SEED = 20261222
PER_ROUND = 10
ROUNDS = 10

FIELDS = ["mdr_report_key", "group", "date_received", "in_recall_family"]
PROMPT_FIELDS = ["product_code", "brand_name", "model_number", "event_type"]


def draw(
    reports: pd.DataFrame, per_round: int = PER_ROUND, rounds: int = ROUNDS, seed: int = SEED
) -> pd.DataFrame:
    df = reports.copy()
    df["mdr_report_key"] = df["mdr_report_key"].astype(str)
    df["text"] = [report_text(e, m) for e, m in zip(df["event_text"], df["mfr_text"], strict=True)]
    df = df[df["text"].str.len() > 0]
    df["month"] = df["date_received"].dt.strftime("%Y-%m")
    # Sort first so the draw does not depend on the order of rows in the dataset.
    df = df.sort_values("mdr_report_key").sample(frac=1, random_state=seed)
    df["month_reports"] = df.groupby(["group", "month"])["mdr_report_key"].transform("size")
    df["round"] = df.groupby(["group", "month"]).cumcount() // per_round + 1
    df = df[df["round"] <= rounds]
    df["text_id"] = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in df["text"]]
    df = df.sort_values("round", kind="stable")  # keeps the shuffle inside a round
    cols = [*FIELDS, "month", "month_reports", "round", "text_id", *PROMPT_FIELDS, "text"]
    return df[cols].reset_index(drop=True)


def to_label(sample: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct narrative, in labeling order."""
    return sample.drop_duplicates("text_id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--force", action="store_true", help="replace an existing sample")
    a = p.parse_args(argv)
    if SAMPLE_PATH.exists() and not a.force:
        print(f"{SAMPLE_PATH} exists; a new sample would orphan its labels. Use --force.")
        return 1
    cols = [*FIELDS, *PROMPT_FIELDS, "event_text", "mfr_text"]
    s = draw(read_reports(a.data_dir, cols))
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    s.to_parquet(SAMPLE_PATH, index=False, compression="zstd", compression_level=19)
    print(f"{len(s):,} reports, {s['text_id'].nunique():,} distinct narratives -> {SAMPLE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
