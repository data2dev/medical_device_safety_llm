"""Draw the README's chart from results/trends/ (needs `pip install -e ".[notebook]"`).

python scripts/readme_chart.py      # writes docs/images/early_warning.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from maude_signal.devices import GROUPS
from maude_signal.labeling.weak import REPO_ROOT

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#c2410c", "#191919", "#666666", "#dcdcda"


def main() -> None:
    d = pd.read_csv(REPO_ROOT / "results" / "trends" / "series_llm.csv")
    d = d[(d["group"] == "minimed600") & (d["label"] == "physical_damage")]
    month = pd.to_datetime(d["month"])
    recall = pd.Timestamp(GROUPS["minimed600"].recall_date)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 3.7), dpi=200)
    ax.fill_between(month, d["low"] * 100, d["high"] * 100, color=BLUE, alpha=0.16, lw=0)
    ax.plot(month, d["share"] * 100, color=BLUE, lw=2)
    alarms = d["alarm"].to_numpy(dtype=bool)
    ax.plot(month[alarms], d["share"][alarms] * 100, "^", color=ORANGE, ms=8, mec="white", mew=1)
    ax.axvline(recall, color=MUTED, ls=(0, (4, 3)), lw=1.2)
    ax.text(recall, 97, f"  Class I recall, {recall:%b %d, %Y}", color=MUTED, va="top")
    first = d[alarms].iloc[0]
    ax.annotate(
        f"First alarm: {pd.Timestamp(first['month']):%B %Y}",
        (pd.Timestamp(first["month"]), first["share"] * 100 - 2),
        xytext=(pd.Timestamp("2019-05-01"), 14),
        ha="center",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax.set(ylim=(0, 101), xlim=(month.iloc[0], month.iloc[-1] + pd.Timedelta(days=12)))
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    years = pd.to_datetime(["2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01"])
    ax.set_xticks(years, [str(y.year) for y in years])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_title(
        "MiniMed 600 insulin pumps: share of reports about physical damage",
        loc="left",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "docs" / "images" / "early_warning.png", facecolor="white")


if __name__ == "__main__":
    main()
