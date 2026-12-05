"""Validation results of the 70% interval, per season (Dec-Apr), as grouped bars.

Four intervals from reports/compare_ibug_summary.csv (scripts/compare_ibug.py):
- Empirical: the empirical interval around the current point forecast
- MQ-XGB + CQR: the previous final interval
- IBUG avg + CQR: the IBUG XGB+LGBM average (k=50, normal) alone
- MQ + IBUG + CQR: the current final interval (k=50, CQR of the averaged raw intervals)
Panels: scaled Winkler (lower is better) on all Dec-Apr days and on holidays, and coverage on the
same subsets against the 70% target.

Run from the repository root:  python -m scripts.plot_interval_results
Output: reports/figures/interval_results.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RUNS = [  # (run in the summary, label, colour)
    ("Empirical interval", "Empirical", "#bdbdbd"),
    ("MQ-XGB + CQR [tuned, win+path], contains point (current)", "MQ-XGB + CQR (previous)", "#f47230"),
    ("IBUG XGB+LGBM avg, k=50, normal + CQR, contains point", "IBUG avg k=50 + CQR", "#00b894"),
    ("MQ + IBUG avg k=50: CQR of the averaged raw intervals, contains point", "MQ + IBUG k=50 + CQR (final)",
     "#257de0"),
]
SEASONS = ["2023-24", "2024-25", "2025-26"]
PANELS = [  # (subset, metric, title, value format)
    ("Dec-Apr", "sWinkler7", "Scaled Winkler, Dec-Apr (lower is better)", "{:.2f}"),
    ("Dec-Apr, holiday", "sWinkler7", "Scaled Winkler, Dec-Apr holidays (lower is better)", "{:.2f}"),
    ("Dec-Apr", "coverage %", "Coverage %, Dec-Apr (target 70%)", "{:.0f}"),
    ("Dec-Apr, holiday", "coverage %", "Coverage %, Dec-Apr holidays (target 70%)", "{:.0f}"),
]
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 9, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def main():
    res = pd.read_csv("reports/compare_ibug_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    n = len(RUNS)
    width = 0.8 / n
    x = np.arange(len(SEASONS))
    for ax, (subset, metric, title, fmt) in zip(axes.flat, PANELS):
        t = res[res["subset"] == subset].pivot(index="run", columns="season", values=metric)
        top = 0
        for i, (run, label, colour) in enumerate(RUNS):
            v = t.loc[run, SEASONS].to_numpy()
            pos = x + (i - (n - 1) / 2) * width
            ax.bar(pos, v, width * 0.92, color=colour, label=label, zorder=2)
            for p, val in zip(pos, v):
                ax.annotate(fmt.format(val), (p, val), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5,
                            color=TEXT if i == n - 1 else MUTED,
                            fontweight="bold" if i == n - 1 else "normal", zorder=4,
                            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
            top = max(top, v.max())
        if metric == "coverage %":
            ax.axhline(70, color=TEXT, lw=1, ls=(0, (4, 3)), zorder=3)
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(0, top * 1.12)
        ax.set_xticks(x, [f"{s} season" for s in SEASONS], color=TEXT)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, color=TEXT, pad=12)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.005, 0.955))
    fig.suptitle("70% interval, rolling-origin validation over three seasons (horizons 1-15)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path("reports/figures/interval_results.png")
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
