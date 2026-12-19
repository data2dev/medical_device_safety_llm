"""Agreement between two label files (self-consistency or two annotators).

    python -m maude_signal.labeling.agreement labels/annotations/amit_gold.csv \\
        labels/annotations/amit_relabel.csv [--out labels/agreement_relabel.md]

Reports, on the reports both files labeled (primary labels only):

* raw agreement (share of reports with the same label);
* Cohen's kappa, with a 95% bootstrap interval;
* per-class agreement: for each class, 2 x both / (times A used it + times B used it)
  (positive specific agreement), which shows which classes the guide leaves unclear;
* the confusion table (rows = first file, columns = second file);
* for a relabel, the median number of days between the two rounds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .annotations import MIN_RELABEL_DAYS, load
from .scheme import CLASS_IDS


def cohen_kappa(a: list[str] | pd.Series, b: list[str] | pd.Series) -> float:
    a, b = pd.Series(list(a)), pd.Series(list(b))
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two label lists of the same, non-zero length")
    po = float((a.values == b.values).mean())
    cats = sorted(set(a) | set(b))
    pa = a.value_counts(normalize=True).reindex(cats, fill_value=0)
    pb = b.value_counts(normalize=True).reindex(cats, fill_value=0)
    pe = float((pa * pb).sum())
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa(a, b, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    a, b = np.asarray(list(a)), np.asarray(list(b))
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        idx = rng.integers(0, len(a), len(a))
        ks.append(cohen_kappa(a[idx], b[idx]))
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def per_class(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    rows = []
    for c in CLASS_IDS:
        na, nb = int((a == c).sum()), int((b == c).sum())
        both = int(((a == c) & (b == c)).sum())
        rows.append(
            {
                "class": c,
                "first": na,
                "second": nb,
                "both": both,
                "agreement": round(2 * both / (na + nb), 3) if na + nb else None,
            }
        )
    return pd.DataFrame(rows)


def compare(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    m = first.merge(second, on="mdr_report_key", suffixes=("_a", "_b"))
    if m.empty:
        raise ValueError("the two files have no labeled reports in common")
    a, b = m["label_a"], m["label_b"]
    out = {
        "n": len(m),
        "raw_agreement": float((a == b).mean()),
        "kappa": cohen_kappa(a, b),
        "kappa_ci95": bootstrap_kappa(a, b) if len(m) >= 10 else None,
        "per_class": per_class(a, b),
        "confusion": pd.crosstab(a, b).reindex(
            index=[c for c in CLASS_IDS if c in set(a)],
            columns=[c for c in CLASS_IDS if c in set(b)],
        ),
        "disagreements": m.loc[a != b, ["mdr_report_key", "label_a", "label_b"]],
    }
    ta = pd.to_datetime(m["labeled_at_a"], errors="coerce", utc=True)
    tb = pd.to_datetime(m["labeled_at_b"], errors="coerce", utc=True)
    gap = (tb - ta).dt.total_seconds() / 86400
    out["median_days_between"] = float(gap.median()) if gap.notna().any() else None
    return out


def to_markdown(r: dict, name_a: str, name_b: str) -> str:
    lines = [
        f"# Label agreement: `{name_a}` vs `{name_b}`",
        "",
        f"- Reports labeled in both: **{r['n']}**",
        f"- Raw agreement: **{r['raw_agreement']:.1%}**",
        f"- Cohen's kappa: **{r['kappa']:.3f}**"
        + (
            f" (95% bootstrap interval {r['kappa_ci95'][0]:.3f} to {r['kappa_ci95'][1]:.3f})"
            if r["kappa_ci95"]
            else ""
        ),
    ]
    if r["median_days_between"] is not None:
        d = r["median_days_between"]
        lines.append(f"- Median days between the two labels: {d:.1f}")
        if 0 <= d < MIN_RELABEL_DAYS:
            lines.append(f"  - Warning: under {MIN_RELABEL_DAYS} days, so memory may inflate it.")
    lines += ["", "## Per class", "", r["per_class"].to_markdown(index=False)]
    lines += ["", "## Confusion (rows: first file, columns: second file)", ""]
    lines += [r["confusion"].to_markdown(), ""]
    if len(r["disagreements"]):
        lines += ["## Disagreements", "", r["disagreements"].to_markdown(index=False), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, help="write the report as Markdown here")
    a = p.parse_args(argv)
    r = compare(load(a.first), load(a.second))
    md = to_markdown(r, a.first.name, a.second.name)
    print(md)
    if a.out:
        a.out.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
