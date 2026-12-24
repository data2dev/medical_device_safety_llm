"""Time-ordered k-fold validation of the TF-IDF baseline, scored against the weak labels.

    python -m maude_signal.baselines.kfold [--folds 5]

Asks whether the model's score holds up over time. Each device group's train period (from
the frozen split) is cut by calendar month into `folds + 1` equal blocks. Fold k trains on
the first k blocks and is scored on block k + 1, so it never trains on reports newer than
the ones it is scored on. The last training month is left out as a buffer, like the main
split. The device groups cover different years, so blocks are counted within each group.

Every fold repeats the whole training recipe of `baselines.tfidf`: C is picked on the last
3 months before the buffer, then the model is refit on everything before the buffer.

Only train-split reports are used, never the test period or the gold set. The labels are
the reporters' problem codes mapped to our classes, which are noisy, so these scores say
how well the model predicts the codes and are not comparable with the gold-set scores.

Writes `results/tfidf_logreg/kfold.json` and `kfold.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ..eval.harness import RESULTS_DIR
from ..eval.metrics import accuracy, macro_f1, per_class
from ..labeling.scheme import CLASS_IDS
from ..labeling.split import load_frozen
from . import train_data
from .tfidf import C_GRID, make_pipeline

BUFFER_MONTHS = 1
DEV_MONTHS = 3


def month_index(df: pd.DataFrame, frozen: dict) -> pd.Series:
    """Calendar months since the start of each row's group window (first month = 0)."""
    start = df["group"].map(
        {k: pd.Timestamp(g["window_start"]) for k, g in frozen["groups"].items()}
    )
    d = df["date_received"]
    return (d.dt.year - start.dt.year) * 12 + d.dt.month - start.dt.month


def n_train_months(g: dict) -> int:
    """Calendar months in a group's train period (the first one may be partial)."""
    a, b = pd.Timestamp(g["window_start"]), pd.Timestamp(g["buffer_start"])
    return (b.year - a.year) * 12 + b.month - a.month


def fold_parts(df: pd.DataFrame, frozen: dict, k: int, folds: int = 5) -> pd.Series:
    """'train' / 'dev' / 'buffer' / 'test' / '' (later than the fold) for fold k = 1..folds."""
    if not 1 <= k <= folds:
        raise ValueError(f"fold {k} of {folds}")
    m = month_index(df, frozen)
    months = df["group"].map({key: n_train_months(g) for key, g in frozen["groups"].items()})
    test_start = months * k // (folds + 1)
    test_end = months * (k + 1) // (folds + 1)
    out = pd.Series("", index=df.index, dtype="object")
    out[m < test_end] = "test"
    out[m < test_start] = "buffer"
    out[m < test_start - BUFFER_MONTHS] = "dev"
    out[m < test_start - BUFFER_MONTHS - DEV_MONTHS] = "train"
    return out


def _scores(rows: pd.DataFrame) -> dict:
    y, p = rows["weak_label"], rows["pred"]
    return {"n": len(rows), "macro_f1": macro_f1(y, p), "accuracy": accuracy(y, p)}


def run_fold(df: pd.DataFrame, parts: pd.Series, per_class_cap: int, seed: int = 0) -> dict:
    """Train on one fold's past, score its test block."""
    tr = train_data.balanced_sample(df[parts == "train"], per_class_cap, seed)
    dev = train_data.balanced_sample(df[parts == "dev"], per_class_cap // 4, seed)
    dev_scores = {}
    for C in C_GRID:
        pipe = make_pipeline(C).fit(tr["text"], tr["weak_label"])
        dev_scores[C] = macro_f1(dev["weak_label"], pipe.predict(dev["text"]))
    best_c = max(dev_scores, key=dev_scores.get)
    full = pd.concat([tr, dev], ignore_index=True)
    pipe = make_pipeline(best_c).fit(full["text"], full["weak_label"])

    test = df[parts == "test"].copy()
    test["pred"] = pipe.predict(test["text"])
    # Balanced like the dev sample in baselines.tfidf, so the two scores can be compared.
    bal = train_data.balanced_sample(test, per_class_cap // 4, seed)
    pc = per_class(bal["weak_label"], bal["pred"])
    return {
        "train_rows": len(full),
        "C": best_c,
        "dev_macro_f1": dev_scores[best_c],
        "test_months": {
            g: [f"{d.min():%Y-%m}", f"{d.max():%Y-%m}"]
            for g, d in test.groupby("group")["date_received"]
        },
        "balanced": _scores(bal),
        "all_reports": _scores(test),
        "by_group": {g: _scores(rows) for g, rows in bal.groupby("group")},
        "per_class": {c: pc.loc[c, ["f1", "support"]].to_dict() for c in CLASS_IDS},
    }


def summarize(folds: list[dict]) -> dict:
    """Mean, standard deviation and range over folds."""

    def stat(values) -> dict:
        s = pd.Series(list(values), dtype=float)
        return {"mean": s.mean(), "sd": s.std(), "min": s.min(), "max": s.max()}

    return {
        "macro_f1_balanced": stat(f["balanced"]["macro_f1"] for f in folds),
        "accuracy_balanced": stat(f["balanced"]["accuracy"] for f in folds),
        "macro_f1_all_reports": stat(f["all_reports"]["macro_f1"] for f in folds),
        "accuracy_all_reports": stat(f["all_reports"]["accuracy"] for f in folds),
        "by_group_macro_f1": {
            g: stat(f["by_group"][g]["macro_f1"] for f in folds) for g in folds[0]["by_group"]
        },
    }


def report_md(res: dict) -> str:
    folds, s = res["folds"], res["summary"]
    b = s["macro_f1_balanced"]
    rows = [
        {
            "Fold": i,
            "Train rows": f"{f['train_rows']:,}",
            "C": f["C"],
            "Test rows (balanced)": f"{f['balanced']['n']:,}",
            "Macro-F1": f"{f['balanced']['macro_f1']:.3f}",
            "Accuracy": f"{f['balanced']['accuracy']:.3f}",
            "Test rows (all)": f"{f['all_reports']['n']:,}",
            "Macro-F1 (all)": f"{f['all_reports']['macro_f1']:.3f}",
            "Accuracy (all)": f"{f['all_reports']['accuracy']:.3f}",
        }
        for i, f in enumerate(folds, 1)
    ]
    names = [f"fold {i}" for i in range(1, len(folds) + 1)]
    groups = pd.DataFrame(
        {
            n: {
                g: f"{v['macro_f1']:.2f} ({' to '.join(f['test_months'][g])})"
                for g, v in f["by_group"].items()
            }
            for n, f in zip(names, folds, strict=True)
        }
    )
    classes = pd.DataFrame(
        {
            n: {
                c: f"{v['f1']:.2f} ({v['support']:.0f})" if v["support"] else "none"
                for c, v in f["per_class"].items()
            }
            for n, f in zip(names, folds, strict=True)
        }
    )
    return "\n".join(
        [
            "# TF-IDF + logistic regression: time-ordered k-fold",
            "",
            f"Mean macro-F1 **{b['mean']:.3f}** (SD {b['sd']:.3f}, range {b['min']:.3f}–"
            f"{b['max']:.3f}) over {len(folds)} folds, scored against the **weak labels** "
            "(reporters' problem codes), not the hand-labeled gold set. Do not compare it with "
            "the gold-set scores in `report.md`.",
            "",
            "Each fold trains on the earlier months of every device group's train period and is "
            "scored on the next block of months, with one unused month between them. C is picked "
            "inside each fold. The balanced test sample caps each class and device group, like "
            'the training sample; "all" scores every weak-labeled report in the block, about '
            "as they arrive (identical narratives counted once).",
            "",
            pd.DataFrame(rows).to_markdown(index=False),
            "",
            "Macro-F1 per device group, balanced sample (test months):",
            "",
            groups.to_markdown(),
            "",
            "F1 per class, balanced sample (test reports):",
            "",
            classes.to_markdown(),
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--per-class", type=int, default=6000, help="training rows per class (cap)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4, help="folds to run at once")
    a = p.parse_args(argv)

    from joblib import Parallel, delayed

    df, frozen = train_data.load(a.data_dir), load_frozen()
    jobs = []
    for k in range(1, a.folds + 1):
        parts = fold_parts(df, frozen, k, a.folds)
        used = parts.isin(["train", "dev", "test"])
        jobs.append(delayed(run_fold)(df[used], parts[used], a.per_class, a.seed))
    folds = Parallel(n_jobs=a.jobs)(jobs)
    for k, f in enumerate(folds, 1):
        print(
            f"fold {k}: train {f['train_rows']:,}, C={f['C']}, "
            f"macro-F1 {f['balanced']['macro_f1']:.3f} balanced, "
            f"{f['all_reports']['macro_f1']:.3f} all reports"
        )
    res = {
        "method": "tfidf_logreg",
        "labels": "weak labels (reporter problem codes), train split only",
        "per_class_cap": a.per_class,
        "seed": a.seed,
        "summary": summarize(folds),
        "folds": folds,
    }
    out = RESULTS_DIR / "tfidf_logreg"
    (out / "kfold.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "kfold.md").write_text(report_md(res))
    print(json.dumps(res["summary"]["macro_f1_balanced"], default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
