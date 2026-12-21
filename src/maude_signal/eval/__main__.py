"""python -m maude_signal.eval table | score NAME PREDICTIONS.csv [--description ...]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .harness import RESULTS_DIR, RunInfo, results_table, score_file


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table", help="write results/RESULTS.md from results/*/metrics.json")
    t.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    s = sub.add_parser("score", help="score a CSV with mdr_report_key,label columns")
    s.add_argument("name")
    s.add_argument("predictions", type=Path)
    s.add_argument("--description", default="")
    s.add_argument("--cost-usd", type=float, default=0.0)
    s.add_argument("--seconds", type=float, default=None)
    s.add_argument("--trained-on", default="")
    s.add_argument("--hardware", default="")
    s.add_argument(
        "--meta", type=Path, help="JSON of run details to keep (e.g. the transformer's run file)"
    )
    s.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    a = p.parse_args(argv)
    if a.cmd == "score":
        extra = json.loads(a.meta.read_text()) if a.meta else {}
        seconds = a.seconds if a.seconds is not None else extra.get("predict_seconds")
        info = RunInfo(
            description=a.description,
            trained_on=a.trained_on,
            cost_usd=a.cost_usd,
            seconds=seconds,
            hardware=a.hardware or extra.get("device", ""),
            extra=extra,
        )
        m = score_file(a.name, a.predictions, info, results_dir=a.results_dir)
        print(f"{a.name}: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}")
    table = results_table(a.results_dir)
    (a.results_dir).mkdir(parents=True, exist_ok=True)
    (a.results_dir / "RESULTS.md").write_text("# Results on the gold set\n\n" + table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
