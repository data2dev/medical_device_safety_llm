"""Time-based train/test split, frozen to `labels/split.json`.

For each device group, by `date_received`:

* **test**: the last `test_months` calendar months of the group's window (the gold set is
  drawn from here);
* **buffer**: the `buffer_months` before that, used by nobody, so follow-ups and
  near-duplicate reports of one event are less likely to land on both sides;
* **train**: everything earlier (weak-label training data and the RAG retrieval pool).

Splitting by time, not at random, matches how the classifier would be used (trained on
the past, run on new reports) and keeps the test set from leaking through near-duplicates.

`labels/split.json` freezes the rule, the cut dates, the counts and a SHA-256 of the sorted
report keys in each part. `check` recomputes the split on the current data and reports
whether it still matches (openFDA can add late reports to old months).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..devices import GROUPS, DeviceGroup
from .weak import REPO_ROOT

SPLIT_FILE = REPO_ROOT / "labels" / "split.json"
SPLITS = ("train", "buffer", "test")


@dataclass(frozen=True)
class SplitRule:
    test_months: int = 6
    buffer_months: int = 1

    def cuts(self, g: DeviceGroup) -> dict[str, str]:
        """First day of the test and buffer periods for one group (ISO dates)."""
        end_month = pd.Timestamp(g.end).to_period("M")
        test_start = (end_month - (self.test_months - 1)).to_timestamp()
        buffer_start = (end_month - (self.test_months + self.buffer_months - 1)).to_timestamp()
        return {
            "window_start": g.start.isoformat(),
            "buffer_start": buffer_start.date().isoformat(),
            "test_start": test_start.date().isoformat(),
            "window_end": g.end.isoformat(),
        }


def assign(df: pd.DataFrame, cuts: dict[str, dict[str, str]]) -> pd.Series:
    """'train' / 'buffer' / 'test' for each row, by group and date_received."""
    out = pd.Series("train", index=df.index, dtype="object")
    for key, c in cuts.items():
        rows = df["group"] == key
        d = df.loc[rows, "date_received"]
        out.loc[d[d >= pd.Timestamp(c["buffer_start"])].index] = "buffer"
        out.loc[d[d >= pd.Timestamp(c["test_start"])].index] = "test"
    return out


def key_hash(keys: pd.Series) -> str:
    return hashlib.sha256("\n".join(sorted(keys.astype(str))).encode()).hexdigest()


def summarize(df: pd.DataFrame, split: pd.Series, rule: SplitRule, cuts: dict) -> dict:
    groups = {}
    for key, c in cuts.items():
        rows = df["group"] == key
        groups[key] = {
            **c,
            "counts": {s: int(((split == s) & rows).sum()) for s in SPLITS},
            "sha256": {s: key_hash(df.loc[(split == s) & rows, "mdr_report_key"]) for s in SPLITS},
        }
    return {
        "rule": {
            "by": "date_received",
            "test_months": rule.test_months,
            "buffer_months": rule.buffer_months,
            "description": (
                "per group: test = last test_months calendar months of the window; "
                "buffer = the buffer_months before (unused); train = everything earlier"
            ),
        },
        "groups": groups,
    }


def make_split(
    df: pd.DataFrame, groups: list[DeviceGroup], rule: SplitRule | None = None
) -> tuple[pd.Series, dict]:
    rule = rule or SplitRule()
    cuts = {g.key: rule.cuts(g) for g in groups}
    split = assign(df, cuts)
    return split, summarize(df, split, rule, cuts)


def load_frozen(path: Path = SPLIT_FILE) -> dict:
    return json.loads(path.read_text())


def split_from_frozen(df: pd.DataFrame, frozen: dict) -> pd.Series:
    """Apply the frozen cut dates (not the rule) to a reports table."""
    return assign(df, frozen["groups"])


def compare(df: pd.DataFrame, frozen: dict) -> list[str]:
    """Differences between the frozen split and the same cut dates on the current data."""
    split = split_from_frozen(df, frozen)
    diffs = []
    for key, g in frozen["groups"].items():
        rows = df["group"] == key
        for s in SPLITS:
            n = int(((split == s) & rows).sum())
            h = key_hash(df.loc[(split == s) & rows, "mdr_report_key"])
            if h != g["sha256"][s]:
                diffs.append(f"{key}.{s}: {n:,} reports now, {g['counts'][s]:,} when frozen")
    return diffs


def read_reports(data_dir: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "processed" / "reports.parquet", columns=columns)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["freeze", "check"])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=SPLIT_FILE)
    p.add_argument("--force", action="store_true", help="overwrite an existing frozen split")
    a = p.parse_args(argv)
    df = read_reports(a.data_dir, ["mdr_report_key", "group", "date_received"])

    if a.command == "freeze":
        if a.out.exists() and not a.force:
            print(f"{a.out} exists; the split is frozen. Use --force to replace it.")
            return 1
        groups = [GROUPS[k] for k in sorted(df["group"].unique())]
        _, summary = make_split(df, groups)
        a.out.write_text(json.dumps(summary, indent=1) + "\n")
        for k, g in summary["groups"].items():
            print(k, g["counts"])
        print(f"froze split to {a.out}")
        return 0

    diffs = compare(df, load_frozen(a.out))
    if diffs:
        print("Current data differs from the frozen split (same cut dates):")
        print("\n".join(f"  {d}" for d in diffs))
        print("The gold set is unaffected; retrain on the current train part or re-freeze.")
        return 1
    print("Current data matches the frozen split.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
