"""Evaluation on the hand-labeled gold set. Every method, classical or LLM, is scored here."""

from .data import load_gold, report_text
from .harness import RESULTS_DIR, Method, RunInfo, results_table, run, score, score_file

__all__ = [
    "RESULTS_DIR",
    "Method",
    "RunInfo",
    "load_gold",
    "report_text",
    "results_table",
    "run",
    "score",
    "score_file",
]
