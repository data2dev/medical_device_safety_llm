"""LLM pre-labels for the gold set (suggestions only, never gold labels).

The gold set is **LLM-assisted, human-reviewed**: an LLM read every sampled report and
suggested a primary label, an optional secondary label, a confidence (`sure` / `unsure`)
and a one-line reason. The labeling app shows the suggestion beside the report during the
`gold` pass; the annotator makes and saves every final label, and those labels live in
`labels/annotations/`, never here.

Suggestions are hidden in the `relabel` and `second` tasks, so the self-consistency and
inter-annotator checks are not anchored on them.

The file has the same label columns as an annotation file, so it can be compared with the
final labels directly:

    python -m maude_signal.labeling.agreement labels/prelabels/claude_v1.csv \\
        labels/annotations/amit_gold.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .annotations import load
from .sample import LABELS_DIR

PRELABELS_PATH = LABELS_DIR / "prelabels" / "claude_v1.csv"
CONFIDENCE = ("sure", "unsure")
# Tasks that show suggestions. The relabel and second-annotator passes stay blind.
SHOW_IN_TASKS = ("gold",)


def load_prelabels(path: Path = PRELABELS_PATH) -> pd.DataFrame:
    """Validated suggestions, one row per report, indexed by `mdr_report_key`.

    Columns: `label`, `secondary_label`, `confidence`, `reason`. Empty if the file is missing.
    """
    cols = ["label", "secondary_label", "confidence", "reason"]
    if not Path(path).exists():
        return pd.DataFrame(columns=cols).rename_axis("mdr_report_key")
    df = load(path)  # validates class ids and de-duplicates
    raw = pd.read_csv(path, dtype=str, keep_default_na=False).drop_duplicates(
        "mdr_report_key", keep="last"
    )
    if "confidence" not in raw:
        raw["confidence"] = ""
    conf = raw.set_index("mdr_report_key")["confidence"].str.strip().str.lower()
    df = df.set_index("mdr_report_key")
    df["confidence"] = conf.reindex(df.index).fillna("")
    # Fall back to the unsure flag if the confidence column is missing or blank.
    blank = ~df["confidence"].isin(CONFIDENCE)
    df.loc[blank, "confidence"] = df.loc[blank, "unsure"].map({True: "unsure", False: "sure"})
    df["reason"] = df["note"]
    return df[cols]


def shows_suggestions(task: str) -> bool:
    return task in SHOW_IN_TASKS
