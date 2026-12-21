"""Weak-label training data for the classical baselines.

    python -m maude_signal.baselines.train_data     # writes data/processed/train_weak.parquet

Rows: reports in the **train** part of the frozen split that have a single weak label
(`labeling.weak`). Reports with an identical narrative are kept once (MAUDE repeats
boilerplate). The last `dev_months` months of each group's train period are marked `dev`:
models pick hyperparameters there, scored against weak labels, so the gold set is used
only for the final score.

The parquet is small (key, group, date, text, weak label, train/dev) so it can be
uploaded to Kaggle or Hugging Face to fine-tune the transformer on a free GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ..eval.data import report_text
from ..labeling.split import load_frozen, read_reports, split_from_frozen
from ..labeling.weak import add_weak_labels

COLUMNS = [
    "mdr_report_key",
    "group",
    "date_received",
    "product_problems",
    "event_text",
    "mfr_text",
]
OUT_NAME = "train_weak.parquet"


def build(reports: pd.DataFrame, frozen: dict, dev_months: int = 3) -> pd.DataFrame:
    df = reports.copy()
    df["split"] = split_from_frozen(df, frozen)
    df = df[df["split"] == "train"]
    df = add_weak_labels(df)
    df = df[df["weak_label"] != ""]
    df["text"] = [report_text(e, m) for e, m in zip(df["event_text"], df["mfr_text"], strict=True)]
    df = df[df["text"].str.len() > 0]
    df = df.sort_values("date_received").drop_duplicates("text", keep="last")
    df["part"] = "train"
    for key, g in frozen["groups"].items():
        dev_start = pd.Timestamp(g["buffer_start"]) - pd.DateOffset(months=dev_months)
        df.loc[(df["group"] == key) & (df["date_received"] >= dev_start), "part"] = "dev"
    cols = ["mdr_report_key", "group", "date_received", "text", "weak_label", "part"]
    return df[cols].reset_index(drop=True)


def load(data_dir: Path = Path("data"), rebuild: bool = False) -> pd.DataFrame:
    path = data_dir / "processed" / OUT_NAME
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    df = build(read_reports(data_dir, COLUMNS), load_frozen())
    df.to_parquet(path, index=False)
    return df


def balanced_sample(
    df: pd.DataFrame, per_class: int, seed: int = 0, by_group: bool = True
) -> pd.DataFrame:
    """At most `per_class` rows per class (split evenly over device groups if `by_group`),
    so the 300k insulin-pump reports do not drown the two smaller groups."""
    parts = []
    keys = ["weak_label", "group"] if by_group else ["weak_label"]
    n_groups = df["group"].nunique() if by_group else 1
    cap = max(1, per_class // n_groups)
    for _, g in df.groupby(keys):
        parts.append(g.sample(min(len(g), cap), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    a = p.parse_args(argv)
    df = load(a.data_dir, rebuild=True)
    print(f"wrote {len(df):,} rows to {a.data_dir / 'processed' / OUT_NAME}")
    print(pd.crosstab(df["weak_label"], [df["part"], df["group"]]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
