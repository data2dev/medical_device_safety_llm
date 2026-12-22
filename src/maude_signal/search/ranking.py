"""How relevant are the top 10 results? A small check with regex relevance.

    python -m maude_signal.search.ranking      # needs the search index

Each query has a regex that a relevant narrative should match, written by hand before the
setups were compared. A regex misses other wordings and accepts a few wrong ones, so the numbers
compare search setups; they are not an accuracy to quote alone. The embedding model and
the reranking depth were chosen with these queries, so the score is a little optimistic.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ..labeling.weak import REPO_ROOT
from .engine import SearchEngine

_MRI_OFF = (
    r"(exit|out of|turn off|turning off|disable|deactivate|stuck in|remained in|leave)"
    r"[a-z' ]{0,30}mri mode"
)
_FAINT = r"(syncop|faint|loss of capture|dizz)"
QUERIES: tuple[tuple[str, str, str], ...] = (
    ("Patient could not turn off MRI mode", "abbott_scs", _MRI_OFF),
    (
        "What happened when a patient could not take the stimulator out of MRI mode?",
        "abbott_scs",
        _MRI_OFF,
    ),
    (
        "Patient could not put the stimulator into MRI mode",
        "abbott_scs",
        r"(enter|into|activate|enable|initiate|set)[a-z' ]{0,30}mri mode",
    ),
    (
        "Patient controller lost its connection to the stimulator",
        "abbott_scs",
        r"(unable to|could not|not able to|cannot|lost|unable)[a-z' ]{0,40}"
        r"(communicat|connect|pair)",
    ),
    ("The generator site was infected", "abbott_scs", r"infect"),
    (
        "Sensor glucose reading did not match the fingerstick",
        "minimed600",
        r"(differen|discrepan|inaccura)[a-z' ]{0,60}(glucose|reading|sg|bg|sensor)",
    ),
    (
        "Reservoir would not lock because the retainer ring was broken",
        "minimed600",
        r"(not|unable to)[a-z' ]{0,15}lock[a-z' ]{0,8}(in|into)",
    ),
    (
        "Pump buttons did not respond",
        "minimed600",
        r"(button|keypad)[a-z' ]{0,40}(unresponsive|not respond|not work|stuck|hard)"
        r"|(unresponsive|stuck)[a-z' ]{0,10}(button|keypad)",
    ),
    (
        "Pump alarm could not be heard",
        "minimed600",
        r"no audio|no sound|not hear|not audible|inaudible|audio|speaker|unable to hear",
    ),
    (
        "Pacing was inhibited by noise on the lead",
        "bsc_pacemaker",
        r"nois[a-z', ()]{0,120}(inhibit|pause)|(inhibit|pause)[a-z', ()]{0,120}nois",
    ),
    (
        "Battery ran down sooner than expected",
        "bsc_pacemaker",
        r"(premature|early|faster|sooner)[a-z' ]{0,30}(deplet|battery|than expected)",
    ),
    (
        "Safety mode with loss of capture or fainting",
        "bsc_pacemaker",
        rf"safety mode.{{0,400}}{_FAINT}|{_FAINT}.{{0,400}}safety mode",
    ),
)
OUT = REPO_ROOT / "results" / "search" / "ranking.json"


class KeepOrder:
    """Stands in for the reranker to score the embedding search alone."""

    def predict(self, pairs):
        return [0.0] * len(pairs)


def precision(engine: SearchEngine, k: int = 10) -> dict[str, float]:
    out = {}
    for query, group, pattern in QUERIES:
        hits = engine.search(query, k=k, group=group)
        good = sum(bool(re.search(pattern, " ".join(h.text.lower().split()))) for h in hits)
        out[query] = good / k
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    a = p.parse_args(argv)
    engine = SearchEngine(a.data_dir)
    reranker = engine.reranker
    result = {"metric": "share of the top 10 results that match the query's regex"}
    for name, r in (("embeddings_only", KeepOrder()), ("with_reranker", reranker)):
        engine.reranker = r
        scores = precision(engine)
        result[name] = {"mean": round(sum(scores.values()) / len(scores), 3), "queries": scores}
        print(name, result[name]["mean"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
