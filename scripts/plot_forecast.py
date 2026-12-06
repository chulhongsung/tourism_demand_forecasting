"""Chart a forecast file from scripts/forecast.py next to the recent actuals.

Run from the repository root:
    python -m scripts.plot_forecast [reports/forecasts/forecast_<T>.csv] [--weeks 8]
Output: reports/figures/forecast_<T>.png (total of all series, then each of the 20 series; the
70% interval is shaded on the series panels when the file has one).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tfc.data import load_wide

TEXT, MUTED, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f3e7c9"
FINAL, C1, C2, C3 = "#257de0", "#f47230", "#00b894", "#9b59b6"
COLORS = [C1, C2, C3]
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 8, "savefig.dpi": 120, "savefig.bbox": "tight",
})


def kfmt(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:.0f}")


def components(fc):
    """The forecasts averaged into the final one: GBDT, Chronos-3 and the fine-tuned Chronos-2 when the
    file has them, else XGBoost and LightGBM (files from before Chronos-3 was added)."""
    if "chronos_q50" in fc:
        comps = [("gbdt", "GBDT (XGBoost + LightGBM)"), ("chronos_q50", "Chronos-3 median")]
        if "chronos2_q50" in fc:
            comps.append(("chronos2_q50", "Chronos-2 median (fine-tuned)"))
        return comps
    return [("xgb", "XGBoost"), ("lgbm", "LightGBM")]


def panel(ax, actual, fc, title, comps, band=True):
    origin = fc.index.min() - pd.Timedelta(days=1)
    ax.axvspan(origin + pd.Timedelta(hours=12), fc.index.max() + pd.Timedelta(hours=12), color=SHADE, lw=0)
    ax.plot(actual.index, actual.values, color=TEXT, lw=1)
    last = actual.loc[[origin]]
    if band and "lower" in fc:
        ax.fill_between(fc.index, fc["lower"], fc["upper"], color=FINAL, alpha=0.15, lw=0)
    for col, color, lw, ls in [(c, k, 1, "--") for (c, _), k in zip(comps, COLORS)] + [("forecast", FINAL, 1.8, "-")]:
        s = pd.concat([last, fc[col]])
        ax.plot(s.index, s.values, color=color, lw=lw, ls=ls)
    ax.set_ylim(0)
    ax.set_title(title)
    kfmt(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=None)
    ap.add_argument("--weeks", type=int, default=8)
    args = ap.parse_args()
    path = Path(args.path) if args.path else sorted(Path("reports/forecasts").glob("forecast_*.csv"))[-1]
    fc = pd.read_csv(path, parse_dates=["origin", "target_date"])
    origin = fc["origin"].iloc[0]
    wide = load_wide().loc[origin - pd.Timedelta(days=7 * args.weeks - 1): origin]
    series = sorted(fc["series"].unique())

    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(6, 4, height_ratios=[1.4, 1, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    comps = components(fc)
    total = fc.groupby("target_date")[["forecast", *(c for c, _ in comps)]].sum()
    # the sum of per-series quantiles is not a quantile of the sum, so no band on the total
    panel(ax, wide.sum(axis=1), total, "All 20 series", comps, band=False)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    for i, s in enumerate(series):
        a = fig.add_subplot(gs[1 + i // 4, i % 4])
        f = fc[fc["series"] == s].set_index("target_date")
        panel(a, wide[s], f, s.replace("Express Rail Link West Kowloon", "XRL West Kowloon"), comps)
        a.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=3))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    handles = [plt.Line2D([], [], color=TEXT, lw=1, label="Actual"),
               plt.Line2D([], [], color=FINAL, lw=1.8, label="Forecast (average)"),
               *(plt.Line2D([], [], color=k, lw=1, ls="--", label=lab) for (_, lab), k in zip(comps, COLORS))]
    if "lower" in fc:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=FINAL, alpha=0.15, label="70% interval"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(f"Forecast from {origin.date()} (days 1-15, shaded) after the last {args.weeks} weeks of actuals",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path("reports/figures") / f"forecast_{origin.date()}.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
