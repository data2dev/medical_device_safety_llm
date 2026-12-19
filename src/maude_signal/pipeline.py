"""Phase 1 pipeline: openFDA -> raw Parquet -> cleaned Parquet + DuckDB.

    python -m maude_signal.pipeline              # incremental download, then rebuild
    python -m maude_signal.pipeline --offline    # rebuild from raw files only
    python -m maude_signal.pipeline --recheck    # compare every month's openFDA total

Layout under --data-dir (git-ignored):

    raw/manifest.json                  what was downloaded, per group and month
    raw/<group>/<YYYY-MM>.parquet      flattened reports, text as served by openFDA
    processed/reports.parquet          cleaned, de-duplicated reports (all groups)
                                       (no `narrative` column: see the DuckDB view)
    processed/quality_report.json      cleaning counts and every data-quality check
    maude.duckdb                       `reports` view plus SQL views (see sql/views.sql)

The processed files are replaced only when every data-quality check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from importlib.resources import files
from pathlib import Path

import duckdb
import pandas as pd

from .clean import clean
from .devices import GROUPS, DeviceGroup
from .extract import RAW_SCHEMA, Manifest, extract_group
from .openfda import OpenFDA
from .quality import DataQualityError, Thresholds, assert_ok, run_checks, to_records


def load_raw(raw_dir: Path, group: DeviceGroup) -> pd.DataFrame:
    paths = sorted((raw_dir / group.key).glob("*.parquet"))
    if not paths:
        return RAW_SCHEMA.empty_table().to_pandas()
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def add_device_columns(df: pd.DataFrame, group: DeviceGroup) -> pd.DataFrame:
    df = df.copy()
    df["in_recall_family"] = [
        group.in_recall_family(b, m)
        for b, m in zip(df["brand_name"], df["model_number"], strict=True)
    ]
    df["recall_date"] = pd.Timestamp(group.recall_date)
    df["after_recall"] = df["date_received"] >= df["recall_date"]
    df["window_start"] = pd.Timestamp(group.start)
    df["window_end"] = pd.Timestamp(group.end)
    return df


def write_duckdb(parquet: Path, db_path: Path) -> None:
    tmp = db_path.with_suffix(".tmp.duckdb")
    tmp.unlink(missing_ok=True)
    with duckdb.connect(str(tmp)) as con:
        con.execute(
            f"CREATE TABLE report_fields AS SELECT * FROM read_parquet('{parquet.as_posix()}')"
        )
        con.execute((files("maude_signal") / "sql" / "views.sql").read_text())
    tmp.replace(db_path)


def build(
    data_dir: Path,
    groups: list[DeviceGroup],
    offline: bool = False,
    recheck: bool = False,
    client: OpenFDA | None = None,
    today: date | None = None,
    thresholds: Thresholds | None = None,
    log=print,
) -> dict:
    raw_dir = data_dir / "raw"
    out_dir = data_dir / "processed"
    manifest = Manifest(raw_dir / "manifest.json")

    if not offline:
        client = client or OpenFDA()
        for g in groups:
            log(f"[extract] {g.key}: {g.start} to {g.end}")
            stats = extract_group(
                client, g, raw_dir, manifest, today=today, recheck=recheck, log=log
            )
            log(f"[extract] {g.key}: {stats}")

    frames, steps = [], {}
    for g in groups:
        df, st = clean(load_raw(raw_dir, g), today=today)
        frames.append(add_device_columns(df, g))
        steps[g.key] = st
        log(f"[clean] {g.key}: {st['raw_rows']:,} raw -> {st['clean_rows']:,} clean")
    reports = pd.concat(frames, ignore_index=True)

    checks = run_checks(reports, steps, manifest.data, groups, thresholds or Thresholds())
    report = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "groups": [g.key for g in groups],
        "rows": len(reports),
        "steps": steps,
        "checks": to_records(checks),
        "passed": all(c.ok for c in checks),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=1, default=str))
    for c in checks:
        log(f"[check] {'ok  ' if c.ok else 'FAIL'} {c.group}.{c.name} = {c.value} ({c.limit})")
    assert_ok(checks)  # raises before anything below replaces the last good build

    parquet = out_dir / "reports.parquet"
    tmp = parquet.with_suffix(".tmp.parquet")
    # `narrative` (event text + manufacturer text) is rebuilt by a DuckDB view; storing it
    # would double the file size.
    reports.drop(columns=["narrative"]).to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(parquet)
    write_duckdb(parquet, data_dir / "maude.duckdb")
    log(f"[done] {len(reports):,} reports -> {parquet} and {data_dir / 'maude.duckdb'}")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--groups", nargs="*", default=list(GROUPS), choices=list(GROUPS))
    p.add_argument("--offline", action="store_true", help="skip downloads; rebuild from raw")
    p.add_argument("--recheck", action="store_true", help="re-check every month's total")
    a = p.parse_args(argv)
    try:
        build(a.data_dir, [GROUPS[k] for k in a.groups], offline=a.offline, recheck=a.recheck)
    except DataQualityError as e:
        print(f"\nDATA QUALITY FAILURE\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
