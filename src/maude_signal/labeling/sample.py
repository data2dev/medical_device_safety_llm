"""Draw the gold-set sample from the frozen test split.

    python -m maude_signal.labeling.sample            # writes labels/gold_sample*.csv

Design:

* Only reports in the **test** part of the frozen split (`labels/split.json`).
* **Equal size per device group** (`per_group`, default 100), so the smaller pacemaker
  and stimulator groups are not swamped by the insulin pumps.
* **Stratified by weak label** within each group (the 12 classes, plus `ambiguous` and
  `none`), so rare failure modes appear: every stratum gets `floor` reports (or all of
  them if it has fewer), and the rest is shared in proportion to stratum size.
* No two sampled reports in a group have the same narrative (MAUDE has a lot of
  boilerplate; labeling one text twice teaches nothing).
* Each report keeps its stratum and a **sampling weight** (stratum size / reports drawn),
  so metrics can be re-weighted to the test population later.
* The labeler never sees the problem codes or weak labels; those are in a separate file.
* Two subsets are fixed now: `relabel` (50 reports, re-labeled at least a week later to
  measure self-consistency) and `second` (100 reports for a second annotator).

Outputs (all in `labels/`):

* `gold_sample.csv`: what the labeler sees, in a shuffled order, with empty
  `label`, `secondary_label`, `unsure`, `note` columns (it doubles as a spreadsheet);
* `gold_sample_meta.csv`: stratum, weight, problem codes, weak labels, subset flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .split import load_frozen, read_reports, split_from_frozen
from .weak import REPO_ROOT, add_weak_labels, stratum

LABELS_DIR = REPO_ROOT / "labels"
SEED = 20261219

SHOWN = [
    "item",
    "mdr_report_key",
    "report_number",
    "group",
    "product_code",
    "brand_name",
    "model_number",
    "event_type",
    "date_received",
    "event_text",
    "mfr_text",
]
ANNOTATION = ["label", "secondary_label", "unsure", "note"]


def allocate(sizes: pd.Series, n: int, floor: int) -> pd.Series:
    """Reports to draw per stratum: a floor each, the rest proportional (largest remainder)."""
    sizes = sizes[sizes > 0]
    if sizes.sum() <= n:
        return sizes.copy()
    take = np.minimum(sizes, floor)
    if take.sum() > n:  # more strata than the budget allows: shrink the floor
        return allocate(sizes, n, floor - 1) if floor > 1 else take.where(take.cumsum() <= n, 0)
    left = n - int(take.sum())
    room = sizes - take
    while left > 0 and room.sum() > 0:
        share = room / room.sum() * left
        add = np.minimum(np.floor(share).astype(int), room)
        if add.sum() == 0:  # hand out the remainder one at a time, biggest share first
            order = (share - np.floor(share)).sort_values(ascending=False).index
            for k in order[:left]:
                if room[k] > 0:
                    add[k] = 1
        take += add
        room -= add
        left = n - int(take.sum())
    return take.astype(int)


def draw(pool: pd.DataFrame, per_group: int, floor: int, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified draw per group. `pool` needs group, stratum, narrative columns."""
    picked = []
    for _, g in pool.groupby("group", sort=True):
        sizes = g["stratum"].value_counts()
        uniq = g.drop_duplicates(["stratum", "narrative"])
        quota = allocate(uniq["stratum"].value_counts(), per_group, floor)
        for s, k in quota.items():
            cand = uniq[uniq["stratum"] == s]
            idx = rng.choice(len(cand), size=int(k), replace=False)
            chosen = cand.iloc[np.sort(idx)].copy()
            chosen["stratum_size"] = int(sizes[s])
            chosen["n_drawn"] = int(k)
            chosen["weight"] = sizes[s] / k
            picked.append(chosen)
    return pd.concat(picked, ignore_index=True)


def subset(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.Series:
    """Boolean flag on n rows, spread evenly across groups."""
    flag = pd.Series(False, index=df.index)
    groups = sorted(df["group"].unique())
    per = {g: n // len(groups) + (i < n % len(groups)) for i, g in enumerate(groups)}
    for g, k in per.items():
        idx = df.index[df["group"] == g]
        flag[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
    return flag


def build_sample(
    reports: pd.DataFrame,
    frozen: dict,
    per_group: int = 100,
    floor: int = 5,
    n_relabel: int = 50,
    n_second: int = 100,
    seed: int = SEED,
    code_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (shown, meta), both keyed by mdr_report_key and ordered by `item`."""
    rng = np.random.default_rng(seed)
    df = reports[split_from_frozen(reports, frozen) == "test"]
    df = add_weak_labels(df, code_map)
    df["stratum"] = df["weak_labels"].map(stratum)
    df["narrative"] = (df["event_text"].fillna("") + "\n\n" + df["mfr_text"].fillna("")).str.strip()
    df = df.sort_values("mdr_report_key").reset_index(drop=True)  # draw independent of order

    s = draw(df, per_group, floor, rng)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["item"] = np.arange(1, len(s) + 1)
    s["relabel"] = subset(s, n_relabel, rng)
    s["second_annotator"] = subset(s, n_second, rng)
    s["date_received"] = pd.to_datetime(s["date_received"]).dt.date.astype(str)

    shown = s[SHOWN].copy()
    for c in ANNOTATION:
        shown[c] = ""
    meta = s[
        ["item", "mdr_report_key", "group", "stratum", "stratum_size", "n_drawn", "weight"]
        + ["relabel", "second_annotator"]
    ].copy()
    meta["weak_labels"] = s["weak_labels"].map("|".join)
    meta["product_problems"] = s["product_problems"].map(
        lambda x: "|".join([] if x is None else list(x))
    )
    return shown, meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=LABELS_DIR)
    p.add_argument("--per-group", type=int, default=100)
    p.add_argument("--floor", type=int, default=5)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true", help="overwrite an existing sample")
    a = p.parse_args(argv)

    out = a.out_dir / "gold_sample.csv"
    if out.exists() and not a.force:
        print(f"{out} exists; the gold sample is frozen. Use --force to redraw it.")
        return 1
    cols = [
        "mdr_report_key",
        "report_number",
        "group",
        "product_code",
        "brand_name",
        "model_number",
        "event_type",
        "date_received",
        "event_text",
        "mfr_text",
        "product_problems",
    ]
    shown, meta = build_sample(
        read_reports(a.data_dir, cols), load_frozen(), a.per_group, a.floor, seed=a.seed
    )
    shown.to_csv(out, index=False)
    meta.to_csv(a.out_dir / "gold_sample_meta.csv", index=False)
    print(f"wrote {len(shown)} reports to {out}")
    print(meta.groupby(["group", "stratum"]).size().unstack(0).fillna(0).astype(int))
    return 0


if __name__ == "__main__":
    sys.exit(main())
