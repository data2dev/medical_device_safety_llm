"""Baseline 0: the reporter-assigned problem codes, mapped to our classes.

No model at all: this is the label the weak-label rule gives the report
(`labeling.weak`). It is the bar every text method has to beat, and the "problem codes"
arm of the planned research question. Reports whose codes are ambiguous (two device
faults) get the first of those classes in scheme order; reports with no usable code get
`other_unclear`.
"""

from __future__ import annotations

import sys

import pandas as pd

from ..labeling.sample import LABELS_DIR
from ..labeling.scheme import CLASS_IDS


class ProblemCodes:
    name = "problem_codes"

    def __init__(self, meta: pd.DataFrame | None = None):
        if meta is None:
            meta = pd.read_csv(LABELS_DIR / "gold_sample_meta.csv", dtype={"mdr_report_key": str})
        self.weak = dict(zip(meta["mdr_report_key"], meta["weak_labels"].fillna(""), strict=True))

    def predict(self, df: pd.DataFrame) -> list[str]:
        out = []
        for key in df["mdr_report_key"]:
            classes = [c for c in str(self.weak.get(key, "")).split("|") if c in CLASS_IDS]
            out.append(classes[0] if classes else "other_unclear")
        return out


def main() -> int:
    from ..eval import RunInfo, run

    m = run(
        ProblemCodes(),
        info=RunInfo(
            description=(
                "Reporter-assigned FDA problem codes mapped to the 12 classes with the "
                "weak-label rule (labels/problem_code_map.csv); ambiguous codes take the first "
                "class in scheme order, no codes = other_unclear. No text model."
            ),
            trained_on="none (code map)",
        ),
    )
    print(f"problem_codes: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
