"""Weak labels from reporter-assigned product problem codes.

Every MAUDE report carries one or more FDA product problem codes chosen by the reporter
(mostly the manufacturer). `labels/problem_code_map.csv` maps each code to one class of
the label scheme; a blank label means the code says nothing about the failure mode
("No Apparent Adverse Event") and is ignored.

These labels are noisy: reporters pick codes inconsistently, and a code describes the
problem category, not the narrative. They are for training and retrieval only. Every
method is evaluated against the hand-labeled gold set, never against weak labels.

Rule for one report:

1. Map each code; drop ignored and unmapped codes.
2. If any device-fault class remains, drop the non-fault classes
   (`patient_event`, `use_error`, `other_unclear`).
3. Exactly one class left: that is `weak_label`. More than one: `weak_label` is empty
   (ambiguous) and `weak_labels` keeps all of them. None: `weak_label` is empty.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .scheme import BY_ID, CLASS_IDS, NON_FAULT

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAP = REPO_ROOT / "labels" / "problem_code_map.csv"


def load_code_map(path: Path = DEFAULT_MAP) -> dict[str, str]:
    """problem code (case-insensitive) -> class id, or '' for codes to ignore."""
    out: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            label = (row["label"] or "").strip()
            if label and label not in BY_ID:
                raise ValueError(f"{path}: code {row['problem_code']!r} maps to {label!r}")
            out[row["problem_code"].strip().lower()] = label
    return out


def weak_classes(codes: Iterable[str] | None, code_map: dict[str, str]) -> list[str]:
    """Rule steps 1–2: the classes a report's codes point to, in scheme order."""
    codes = [] if codes is None else codes  # parquet gives numpy arrays
    found = {code_map.get(str(c).strip().lower(), "") for c in codes if c}
    found.discard("")
    if found - set(NON_FAULT):
        found -= set(NON_FAULT)
    return [c for c in CLASS_IDS if c in found]


def weak_label(classes: list[str]) -> str:
    """Rule step 3: the single weak label, or '' when there is none or several."""
    return classes[0] if len(classes) == 1 else ""


def unmapped_codes(codes: Iterable[Iterable[str]], code_map: dict[str, str]) -> pd.Series:
    """Counts of codes that appear in the data but not in the map (to extend the map)."""
    flat = [c for cs in codes for c in (cs if cs is not None else []) if c]
    s = pd.Series(flat, dtype="object")
    return s[~s.str.lower().isin(code_map)].value_counts()


def add_weak_labels(df: pd.DataFrame, code_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Add `weak_labels` (list) and `weak_label` (str, '' if none or ambiguous)."""
    code_map = code_map if code_map is not None else load_code_map()
    df = df.copy()
    df["weak_labels"] = [weak_classes(cs, code_map) for cs in df["product_problems"]]
    df["weak_label"] = df["weak_labels"].map(weak_label)
    return df


def stratum(classes: list[str]) -> str:
    """Sampling stratum for a report: its weak label, 'ambiguous', or 'none'."""
    if len(classes) == 1:
        return classes[0]
    return "ambiguous" if classes else "none"
