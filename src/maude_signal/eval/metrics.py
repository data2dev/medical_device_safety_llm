"""Classification metrics on the gold set, written out so they need no ML library.

All functions take the true and predicted primary labels as equal-length sequences.
A prediction that is not one of the 12 class ids (an LLM's invalid output, a missing
prediction) stays in the data as its own value: it counts against recall of the true
class and never as a correct answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..labeling.scheme import CLASS_IDS

INVALID = "__invalid__"


def _arrays(y_true, y_pred, weights=None):
    t = np.asarray([str(x) for x in y_true], dtype=object)
    p = np.asarray([str(x) if x in CLASS_IDS else INVALID for x in y_pred], dtype=object)
    if len(t) != len(p) or len(t) == 0:
        raise ValueError("need true and predicted labels of the same, non-zero length")
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    return t, p, w


def per_class(y_true, y_pred, weights=None, labels=CLASS_IDS) -> pd.DataFrame:
    """Precision, recall, F1 and support per class (support = true count, unweighted).

    With `weights`, true/false positives are summed with those weights (the gold sample's
    sampling weights re-weight the counts to the whole test population).
    """
    t, p, w = _arrays(y_true, y_pred, weights)
    rows = []
    for c in labels:
        tp = w[(t == c) & (p == c)].sum()
        fp = w[(t != c) & (p == c)].sum()
        fn = w[(t == c) & (p != c)].sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(
            {
                "class": c,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": int((t == c).sum()),
                "predicted": int((p == c).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("class")


def macro_f1(y_true, y_pred, weights=None, labels=CLASS_IDS) -> float:
    """Mean F1 over the classes that occur in `y_true` (classes absent from the gold set
    would score 0 for everyone and say nothing)."""
    pc = per_class(y_true, y_pred, weights, labels)
    present = pc[pc["support"] > 0]
    return float(present["f1"].mean())


def accuracy(y_true, y_pred, weights=None) -> float:
    t, p, w = _arrays(y_true, y_pred, weights)
    return float(w[t == p].sum() / w.sum())


def confusion(y_true, y_pred, labels=CLASS_IDS) -> pd.DataFrame:
    """Counts; rows = gold label, columns = prediction (plus `__invalid__` if any)."""
    t, p, _ = _arrays(y_true, y_pred)
    cols = list(labels) + ([INVALID] if (p == INVALID).any() else [])
    m = pd.crosstab(pd.Categorical(t, list(labels)), pd.Categorical(p, cols), dropna=False)
    m.index.name, m.columns.name = "gold", "predicted"
    return m


def bootstrap_ci(
    y_true, y_pred, stat=macro_f1, n: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval for a statistic, resampling reports."""
    t, p, _ = _arrays(y_true, y_pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(t), len(t))
        vals.append(stat(t[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
