"""Data-quality checks that fail loudly.

`run_checks` returns every check's result; `assert_ok` raises `DataQualityError` listing
all failures at once, so `make data` exits non-zero instead of writing a bad dataset
quietly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .devices import DeviceGroup
from .extract import months


class DataQualityError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    group: str
    ok: bool
    value: float | int | str
    limit: str


@dataclass(frozen=True)
class Thresholds:
    max_empty_share: float = 0.10  # raw reports with no usable narrative
    max_duplicate_share: float = 0.10  # rows removed by de-duplication
    min_download_ratio: float = 0.999  # rows saved / openFDA total, per month


def run_checks(
    clean: pd.DataFrame,
    steps: dict[str, dict],
    manifest: dict[str, dict[str, dict]],
    groups: list[DeviceGroup],
    t: Thresholds | None = None,
) -> list[Check]:
    t = t or Thresholds()
    checks: list[Check] = []
    add = lambda *a: checks.append(Check(*a))  # noqa: E731

    for g in groups:
        df = clean[clean["group"] == g.key]
        st = steps.get(g.key, {})
        mf = manifest.get(g.key, {})

        # Download completeness: every month present, and every month fully saved.
        expected = [m.label for m in months(g.start, g.end)]
        missing = [m for m in expected if m not in mf]
        add(
            "months_downloaded",
            g.key,
            not missing,
            len(expected) - len(missing),
            f"== {len(expected)}" + (f" (missing {missing[:3]})" if missing else ""),
        )
        short = [
            m
            for m, e in mf.items()
            if e["openfda_total"] and e["rows"] / e["openfda_total"] < t.min_download_ratio
        ]
        add(
            "months_complete",
            g.key,
            not short,
            len(short),
            "0 months below download ratio" + (f" (e.g. {short[:3]})" if short else ""),
        )

        add("row_count", g.key, len(df) >= g.min_rows, len(df), f">= {g.min_rows}")

        share = st.get("empty_narrative_share", 0.0)
        add(
            "empty_narrative_share",
            g.key,
            share <= t.max_empty_share,
            round(share, 4),
            f"<= {t.max_empty_share}",
        )

        raw = st.get("raw_rows", 0)
        dup = sum(st.get("dropped_duplicates", {}).values())
        dup_share = dup / raw if raw else 0.0
        add(
            "duplicate_share",
            g.key,
            dup_share <= t.max_duplicate_share,
            round(dup_share, 4),
            f"<= {t.max_duplicate_share}",
        )

        if df.empty:
            continue
        add(
            "unique_mdr_report_key",
            g.key,
            df["mdr_report_key"].is_unique,
            int(df["mdr_report_key"].duplicated().sum()),
            "0 duplicates",
        )

        lo, hi = pd.Timestamp(g.start), pd.Timestamp(g.end)
        outside = int(((df["date_received"] < lo) | (df["date_received"] > hi)).sum())
        add("date_received_in_window", g.key, outside == 0, outside, "0 rows outside")

        bad_code = int((~df["product_code"].isin(g.product_codes)).sum())
        add("product_code_in_group", g.key, bad_code == 0, bad_code, "0 rows")

        have = set(df["month"].dt.strftime("%Y-%m"))
        gaps = [m for m in expected if m not in have]
        add(
            "no_empty_months",
            g.key,
            not gaps,
            len(gaps),
            "0 months with no reports" + (f" (e.g. {gaps[:3]})" if gaps else ""),
        )

        leftover = int(df["narrative"].str.contains(r"\(\s*b\s*\)\s*\(", case=False).sum())
        add("no_raw_redaction_markers", g.key, leftover == 0, leftover, "0 rows")

        no_text = int((df["narrative"] == "").sum())
        add("narrative_present", g.key, no_text == 0, no_text, "0 rows")
    return checks


def assert_ok(checks: list[Check]) -> None:
    bad = [c for c in checks if not c.ok]
    if bad:
        lines = [f"  {c.group}.{c.name} = {c.value} (expected {c.limit})" for c in bad]
        raise DataQualityError(f"{len(bad)} data-quality check(s) failed:\n" + "\n".join(lines))


def to_records(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]
