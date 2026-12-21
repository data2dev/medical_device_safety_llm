"""The gold test set as every method sees it, and the one text field all methods read."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..labeling.sample import LABELS_DIR

GOLD_FIELDS = ["mdr_report_key", "group", "label", "secondary_label", "unsure", "weight"]
TEXT_FIELDS = ["product_code", "brand_name", "model_number", "event_type", "event_text", "mfr_text"]


def report_text(event_text, mfr_text) -> str:
    """Event description, then the manufacturer narrative (the labeler read both)."""
    parts = [str(x).strip() for x in (event_text, mfr_text) if isinstance(x, str) and x.strip()]
    return "\n\n".join(parts)


def load_gold(labels_dir: Path = LABELS_DIR) -> pd.DataFrame:
    """`labels/gold.csv` joined with the report text from `labels/gold_sample.csv`.

    Needs no dataset download: both files are in the repo. Adds a `text` column built by
    `report_text`.
    """
    gold = pd.read_csv(labels_dir / "gold.csv", dtype={"mdr_report_key": str})
    sample = pd.read_csv(labels_dir / "gold_sample.csv", dtype={"mdr_report_key": str})
    df = gold[GOLD_FIELDS].merge(
        sample[["mdr_report_key", *TEXT_FIELDS]], on="mdr_report_key", how="left", validate="1:1"
    )
    df["secondary_label"] = df["secondary_label"].fillna("")
    df["text"] = [report_text(e, m) for e, m in zip(df["event_text"], df["mfr_text"], strict=True)]
    return df
