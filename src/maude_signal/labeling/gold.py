"""Build `labels/gold.csv` from the primary annotator's labels.

    python -m maude_signal.labeling.gold --annotator amit [--partial]

Joins the annotator's `gold` file with the sample metadata, so every gold row carries its
device group, sampling stratum and weight. Fails if any sampled report is unlabeled,
unless `--partial` is given (useful for a progress check).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .annotations import load, path_for
from .sample import LABELS_DIR
from .scheme import SCHEME_VERSION

GOLD_COLUMNS = [
    "mdr_report_key",
    "group",
    "label",
    "secondary_label",
    "unsure",
    "stratum",
    "weight",
    "relabel",
    "second_annotator",
    "annotator",
    "labeled_at",
    "scheme_version",
]


def build_gold(labels: pd.DataFrame, meta: pd.DataFrame, annotator: str) -> pd.DataFrame:
    meta = meta.astype({"mdr_report_key": str})
    extra = set(labels["mdr_report_key"]) - set(meta["mdr_report_key"])
    if extra:
        raise ValueError(f"{len(extra)} labeled report(s) are not in the gold sample")
    g = meta.merge(labels, on="mdr_report_key", how="inner")
    g["annotator"] = annotator
    g["scheme_version"] = SCHEME_VERSION
    return g.sort_values("item")[GOLD_COLUMNS].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotator", default="amit")
    p.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args(argv)
    meta = pd.read_csv(a.labels_dir / "gold_sample_meta.csv", dtype={"mdr_report_key": str})
    labels = load(path_for(a.annotator, "gold", a.labels_dir / "annotations"))
    gold = build_gold(labels, meta, a.annotator)
    missing = len(meta) - len(gold)
    if missing and not a.partial:
        print(f"{missing} of {len(meta)} sampled reports are not labeled yet (use --partial).")
        return 1
    gold.to_csv(a.labels_dir / "gold.csv", index=False)
    print(f"wrote {len(gold)} labels to {a.labels_dir / 'gold.csv'}")
    print(gold["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
