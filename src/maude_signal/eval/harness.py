"""Score any method on the gold set and keep its results in `results/<method>/`.

A method is anything with a `name` and a `predict(df) -> list of labels` (one per row of
the gold frame, which has a `text` column plus device details). Phase 4 LLM methods plug
in the same way, or write a predictions CSV and call `score_file`.

For each method, `results/<name>/` gets:

* `predictions.csv`: mdr_report_key, gold label, prediction (and any extra columns the
  method returned, such as a confidence);
* `metrics.json`: macro-F1 with a bootstrap interval, accuracy, the same re-weighted to
  the test population, per-class and per-group scores, invalid-output share, run time and
  cost;
* `report.md`: per-class table and confusion matrix.

`results/RESULTS.md` is the table across all methods (`python -m maude_signal.eval table`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from ..labeling.scheme import CLASS_IDS, SCHEME_VERSION
from ..labeling.weak import REPO_ROOT
from . import metrics as M
from .data import load_gold

RESULTS_DIR = REPO_ROOT / "results"


class Method(Protocol):
    name: str

    def predict(self, df: pd.DataFrame) -> Sequence[str] | pd.DataFrame: ...


@dataclass
class RunInfo:
    """What a results row needs to say besides the scores."""

    description: str = ""
    trained_on: str = ""  # e.g. "weak labels, train split (120,000 reports)"
    cost_usd: float = 0.0  # total spend for the gold run (0 for local methods)
    seconds: float | None = None  # prediction wall time for the whole gold set
    hardware: str = ""
    extra: dict = field(default_factory=dict)


def compute(gold: pd.DataFrame, pred: Sequence[str], n_boot: int = 1000) -> dict:
    y, p = list(gold["label"]), [str(x) if pd.notna(x) else "" for x in pred]
    sec = list(gold["secondary_label"].fillna(""))
    w = gold["weight"].to_numpy()
    pc = M.per_class(y, p)
    lo, hi = M.bootstrap_ci(y, p, n=n_boot)
    by_group = {}
    for g, rows in gold.groupby("group").groups.items():
        yy = [y[i] for i in gold.index.get_indexer(rows)]
        pp = [p[i] for i in gold.index.get_indexer(rows)]
        by_group[g] = {"n": len(yy), "macro_f1": M.macro_f1(yy, pp), "accuracy": M.accuracy(yy, pp)}
    return {
        "n": len(y),
        "macro_f1": M.macro_f1(y, p),
        "macro_f1_ci95": [lo, hi],
        "accuracy": M.accuracy(y, p),
        "accuracy_primary_or_secondary": sum(
            pp == yy or (pp == ss and ss != "") for yy, pp, ss in zip(y, p, sec, strict=True)
        )
        / len(y),
        "macro_f1_weighted": M.macro_f1(y, p, weights=w),
        "accuracy_weighted": M.accuracy(y, p, weights=w),
        "invalid_share": sum(x not in CLASS_IDS for x in p) / len(p),
        "per_class": pc.reset_index().to_dict(orient="records"),
        "by_group": by_group,
    }


def _report_md(name: str, m: dict, conf: pd.DataFrame, info: RunInfo) -> str:
    pc = pd.DataFrame(m["per_class"]).set_index("class")
    lo, hi = m["macro_f1_ci95"]
    groups = pd.DataFrame(m["by_group"]).T
    lines = [
        f"# {name}",
        "",
        info.description,
        "",
        f"- Gold reports: {m['n']}; macro-F1 **{m['macro_f1']:.3f}** (95% CI {lo:.3f}–{hi:.3f}); "
        f"accuracy {m['accuracy']:.3f}",
        f"- Re-weighted to the test population: macro-F1 {m['macro_f1_weighted']:.3f}, "
        f"accuracy {m['accuracy_weighted']:.3f}",
        f"- Prediction matches the primary or the secondary gold label: "
        f"{m['accuracy_primary_or_secondary']:.3f}",
        f"- Invalid outputs: {m['invalid_share']:.1%}",
    ]
    if info.trained_on:
        lines.append(f"- Trained on: {info.trained_on}")
    lines += [
        "",
        "## Per class",
        "",
        pc.round(3).to_markdown(),
        "",
        "## Per device group",
        "",
        groups.round(3).to_markdown(),
        "",
        "## Confusion matrix (rows = gold, columns = prediction)",
        "",
        conf.to_markdown(),
        "",
    ]
    return "\n".join(lines)


def score(
    name: str,
    pred: Sequence[str] | pd.DataFrame,
    gold: pd.DataFrame | None = None,
    info: RunInfo | None = None,
    results_dir: Path = RESULTS_DIR,
    n_boot: int = 1000,
) -> dict:
    """Score predictions aligned with the rows of `gold` and write `results/<name>/`."""
    gold = load_gold() if gold is None else gold.reset_index(drop=True)
    info = info or RunInfo()
    extra = None
    if isinstance(pred, pd.DataFrame):
        extra = pred.reset_index(drop=True)
        pred = list(extra.pop("label"))
    if len(pred) != len(gold):
        raise ValueError(f"{len(pred)} predictions for {len(gold)} gold reports")
    m = compute(gold, pred, n_boot=n_boot)
    m.update(
        {
            "method": name,
            "description": info.description,
            "trained_on": info.trained_on,
            "cost_usd": info.cost_usd,
            "seconds": info.seconds,
            "seconds_per_1000": None if info.seconds is None else info.seconds / len(gold) * 1000,
            "cost_per_1000_usd": info.cost_usd / len(gold) * 1000,
            "hardware": info.hardware,
            "scheme_version": SCHEME_VERSION,
            "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **info.extra,
        }
    )
    out = results_dir / name
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(
        {
            "mdr_report_key": gold["mdr_report_key"],
            "group": gold["group"],
            "gold": gold["label"],
            "pred": list(pred),
        }
    )
    if extra is not None:
        preds = pd.concat([preds, extra], axis=1)
    preds.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=float) + "\n")
    conf = M.confusion(gold["label"], pred)
    (out / "report.md").write_text(_report_md(name, m, conf, info))
    return m


def run(method: Method, gold: pd.DataFrame | None = None, info: RunInfo | None = None, **kw):
    """Predict the gold set with `method`, time it, and score it."""
    gold = load_gold() if gold is None else gold
    info = info or RunInfo()
    t0 = time.perf_counter()
    pred = method.predict(gold)
    if info.seconds is None:
        info.seconds = time.perf_counter() - t0
    return score(method.name, pred, gold, info, **kw)


def score_file(name: str, path: Path, info: RunInfo | None = None, **kw) -> dict:
    """Score a CSV with `mdr_report_key` and `label` columns (missing reports = invalid)."""
    gold = load_gold()
    df = pd.read_csv(path, dtype={"mdr_report_key": str})
    if df["mdr_report_key"].duplicated().any():
        raise ValueError(f"{path}: duplicate mdr_report_key")
    aligned = gold[["mdr_report_key"]].merge(df, on="mdr_report_key", how="left")
    aligned["label"] = aligned["label"].fillna(M.INVALID)
    return score(name, aligned.drop(columns="mdr_report_key"), gold, info, **kw)


def load_results(results_dir: Path = RESULTS_DIR) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*/metrics.json"))]


def results_table(results_dir: Path = RESULTS_DIR) -> str:
    """Markdown: one row per method, then per-class F1 for every method."""
    res = sorted(load_results(results_dir), key=lambda r: -r["macro_f1"])
    if not res:
        return "No results yet.\n"
    n = res[0]["n"]

    def fmt_list(r):
        v = r.get("list_price_per_1000_usd")
        return "–" if v is None else f"${v:.2f}"

    def fmt_time(r):
        s = r.get("seconds_per_1000")
        return "" if s is None else f"{s:,.1f}"

    rows = [
        {
            "Method": r["method"],
            "Macro-F1": f"{r['macro_f1']:.3f}",
            "95% CI": f"{r['macro_f1_ci95'][0]:.2f}–{r['macro_f1_ci95'][1]:.2f}",
            "Accuracy": f"{r['accuracy']:.3f}",
            "Macro-F1 (re-weighted)": f"{r['macro_f1_weighted']:.3f}",
            "Invalid": f"{r['invalid_share']:.0%}",
            "Cost / 1k reports": f"${r['cost_per_1000_usd']:.2f}",
            "List price / 1k": fmt_list(r),
            "Seconds / 1k reports": fmt_time(r),
            "Trained on": r.get("trained_on", ""),
        }
        for r in res
    ]
    f1 = pd.DataFrame(
        {r["method"]: {c["class"]: c["f1"] for c in r["per_class"]} for r in res}
    ).reindex(CLASS_IDS)
    support = {c["class"]: c["support"] for c in res[0]["per_class"]}
    f1.insert(0, "gold n", [support[c] for c in f1.index])
    return "\n".join(
        [
            f"Gold set: {n} hand-labeled test reports (scheme {res[0]['scheme_version']}). "
            "Macro-F1 averages the classes present in the gold set; the interval is a "
            "bootstrap over reports. Re-weighted = sampling weights applied, i.e. the score "
            "on the whole test period rather than on the stratified sample. Cost is what we "
            "paid (free tiers); list price is what the same tokens would cost on the paid tier. "
            "Seconds = API or compute time (LLM requests carry several reports each).",
            "",
            pd.DataFrame(rows).to_markdown(index=False),
            "",
            "Per-class F1:",
            "",
            f1.round(2).to_markdown(),
            "",
        ]
    )
