"""Baseline 2: TF-IDF + logistic regression trained on the weak labels.

    python -m maude_signal.baselines.tfidf [--per-class 6000]

Trains on a class- and group-balanced sample of the train part of `train_weak.parquet`,
picks the regularization strength C on the dev months (scored against weak labels, never
against gold), refits on train + dev, then scores the gold set. The fitted pipeline is
saved to `data/models/tfidf_lr.joblib` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from ..eval import RunInfo, run
from ..eval.metrics import macro_f1
from . import train_data

C_GRID = (0.3, 1.0, 3.0, 10.0)


def make_pipeline(C: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.5,
                    max_features=200_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "lr",
                LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
            ),
        ]
    )


class TfidfLR:
    name = "tfidf_logreg"

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        proba = self.pipeline.predict_proba(df["text"])
        classes = self.pipeline.classes_
        best = proba.argmax(axis=1)
        return pd.DataFrame({"label": classes[best], "confidence": proba.max(axis=1).round(4)})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--per-class", type=int, default=6000, help="training rows per class (cap)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    import joblib

    df = train_data.load(a.data_dir)
    tr = train_data.balanced_sample(df[df["part"] == "train"], a.per_class, a.seed)
    dev = train_data.balanced_sample(df[df["part"] == "dev"], a.per_class // 4, a.seed)
    print(f"train {len(tr):,} rows, dev {len(dev):,} rows (balanced samples)")

    dev_scores = {}
    for C in C_GRID:
        pipe = make_pipeline(C).fit(tr["text"], tr["weak_label"])
        dev_scores[C] = macro_f1(dev["weak_label"], pipe.predict(dev["text"]))
        print(f"  C={C}: dev macro-F1 vs weak labels {dev_scores[C]:.3f}")
    best_c = max(dev_scores, key=dev_scores.get)

    full = pd.concat([tr, dev], ignore_index=True)
    t0 = time.perf_counter()
    pipe = make_pipeline(best_c).fit(full["text"], full["weak_label"])
    fit_s = time.perf_counter() - t0
    models = a.data_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, models / "tfidf_lr.joblib")

    info = RunInfo(
        description=(
            "TF-IDF (word 1–2-grams, sublinear tf, 200k features) + multinomial logistic "
            f"regression, class-balanced, C={best_c} chosen on dev months vs weak labels."
        ),
        trained_on=f"weak labels, train split, balanced sample ({len(full):,} reports)",
        hardware="CPU",
        extra={
            "dev_macro_f1_vs_weak": dev_scores[best_c],
            "dev_grid": {str(k): v for k, v in dev_scores.items()},
            "fit_seconds": fit_s,
            "train_rows": len(full),
        },
    )
    m = run(TfidfLR(pipe), info=info)
    print(json.dumps({k: m[k] for k in ("macro_f1", "macro_f1_ci95", "accuracy")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
