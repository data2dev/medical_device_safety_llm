"""Read and write hand-label files.

One CSV per annotator and task, `labels/annotations/<annotator>_<task>.csv`:

    mdr_report_key, label, secondary_label, unsure, note, labeled_at, suggested

`suggested` is the LLM pre-label shown while labeling (blank when none was shown), so we
can later measure how often the final label kept the suggestion. Files written before the
column existed still load.

Tasks:

* `gold`: all ~300 sampled reports (the primary annotator; this becomes `gold.csv`);
* `relabel`: the 50-report `relabel` subset, labeled again at least 7 days later without
  looking at the first labels, to measure self-consistency;
* `second`: the 100-report `second_annotator` subset, for a second person.

A filled-in copy of `gold_sample.csv` (label columns completed in a spreadsheet) is also a
valid annotation file: extra columns are ignored.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .sample import LABELS_DIR
from .scheme import validate

ANNOTATIONS_DIR = LABELS_DIR / "annotations"
COLUMNS = [
    "mdr_report_key",
    "label",
    "secondary_label",
    "unsure",
    "note",
    "labeled_at",
    "suggested",
]
TASKS = {
    "gold": None,  # every sampled report
    "relabel": "relabel",
    "second": "second_annotator",
}
MIN_RELABEL_DAYS = 7


def path_for(annotator: str, task: str, root: Path = ANNOTATIONS_DIR) -> Path:
    if task not in TASKS:
        raise ValueError(f"task must be one of {list(TASKS)}")
    name = re.sub(r"[^a-z0-9]+", "-", annotator.strip().lower()).strip("-")
    if not name:
        raise ValueError("annotator name is empty")
    return root / f"{name}_{task}.csv"


def queue(meta: pd.DataFrame, task: str) -> list[str]:
    """Report keys to label for a task, in the sample's shuffled `item` order."""
    flag = TASKS[task]
    rows = meta if flag is None else meta[meta[flag].astype(str).str.lower() == "true"]
    return rows.sort_values("item")["mdr_report_key"].astype(str).tolist()


def _truthy(x) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "x"}


def load(path: Path, strict: bool = True) -> pd.DataFrame:
    """Labeled rows only (blank labels dropped), validated, one row per report."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in COLUMNS:
        if c not in df:
            df[c] = ""
    df = df[COLUMNS].copy()
    df["label"] = df["label"].str.strip()
    df = df[df["label"] != ""]
    errors = []
    for col, empty in [("label", False), ("secondary_label", True)]:
        for i, v in df[col].items():
            try:
                df.at[i, col] = validate(v, allow_empty=empty)
            except ValueError as e:
                errors.append(f"row {i + 2}, {col}: {e}")
    same = (df["secondary_label"] != "") & (df["secondary_label"] == df["label"])
    df.loc[same, "secondary_label"] = ""
    dup = df["mdr_report_key"].duplicated(keep="last")
    if dup.any():
        errors.append(f"{int(dup.sum())} report(s) labeled twice; keeping the last row")
        df = df[~dup]
    if errors and strict:
        raise ValueError(f"{path}:\n  " + "\n  ".join(errors))
    df["unsure"] = df["unsure"].map(_truthy)
    return df.reset_index(drop=True)


def save_one(
    path: Path,
    key: str,
    label: str,
    secondary: str = "",
    unsure: bool = False,
    note: str = "",
    now: datetime | None = None,
    suggested: str = "",
) -> None:
    """Insert or replace one report's label, writing the file atomically."""
    label = validate(label)
    secondary = validate(secondary, allow_empty=True)
    df = load(path)
    df = df[df["mdr_report_key"] != key]
    row = {
        "mdr_report_key": key,
        "label": label,
        "secondary_label": "" if secondary == label else secondary,
        "unsure": unsure,
        "note": note.strip(),
        "labeled_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "suggested": suggested,
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)


def days_since(first: pd.DataFrame, key: str, now: datetime | None = None) -> float | None:
    """Days since `key` was labeled in `first`, or None if it was not (or has no time)."""
    row = first[first["mdr_report_key"] == key]
    if row.empty or not row["labeled_at"].iloc[0]:
        return None
    t = datetime.fromisoformat(row["labeled_at"].iloc[0])
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return ((now or datetime.now(timezone.utc)) - t).total_seconds() / 86400
