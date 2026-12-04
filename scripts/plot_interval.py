"""Point forecast and 70% interval for each series, after the last weeks of actuals.

One panel per series (20 panels): the last --weeks weeks of actual daily arrivals, then the
forecast for T+1 .. T+15 with its 70% interval (lower, upper from scripts/forecast.py) as a band.
Each panel notes the median interval width relative to the forecast. Days in a Mainland 3+ day
holiday block or a Hong Kong general holiday are marked under the axis.

Run from the repository root:
    python -m scripts.plot_interval reports/forecasts/forecast_2026-11-29.csv [--weeks 4]
Output: reports/figures/interval_<T>.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tfc.calendar import build_calendar
from tfc.data import load_wide

BLUE, BAND, TEXT, MUTED, GRID, HOLIDAY = "#257de0", "#cfe2f8", "#191919", "#666666", "#e6e6e6", "#e9a23b"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 8.5, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def kfmt(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("forecast", help="CSV from scripts.forecast (with lower / upper)")
    ap.add_argument("--data", default="data/pre-training_data.xlsx")
    ap.add_argument("--weeks", type=int, default=4, help="weeks of actuals before the origin")
    args = ap.parse_args()

    fc = pd.read_csv(args.forecast, parse_dates=["origin", "target_date"])
    if "lower" not in fc:
        raise SystemExit("the forecast file has no interval (run scripts.forecast without --no-interval)")
    origin = fc["origin"].iloc[0]
    wide = load_wide(args.data).loc[:origin]
    hist = wide.loc[origin - pd.Timedelta(weeks=args.weeks) + pd.Timedelta(days=1):]
    end = fc["target_date"].max()
    cal = build_calendar(hist.index.min(), end)
    hol = cal.index[(cal["cn_long_block"] == 1) | (cal["hk_holiday"] == 1)]

    series = list(wide.columns)
    fig, axes = plt.subplots(5, 4, figsize=(16, 14), sharex=True)
    for ax, s in zip(axes.flat, series):
        f = fc[fc["series"] == s].sort_values("target_date")
        h = hist[s]
        # join the last actual to the first forecast day so the line is continuous
        ax.fill_between(f["target_date"], f["lower"], f["upper"], color=BAND, lw=0, zorder=1,
                        label="70% interval")
        ax.plot(h.index, h.values, color=TEXT, lw=1.3, zorder=3, label="Actual")
        ax.plot([h.index[-1], *f["target_date"]], [h.iloc[-1], *f["forecast"]], color=BLUE, lw=2,
                zorder=4, label="Forecast")
        ax.axvline(origin, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=2)
        lo = min(h.min(), f["lower"].min())
        hi = max(h.max(), f["upper"].max())
        pad = (hi - lo) * 0.12
        ax.set_ylim(max(0, lo - pad * 2), hi + pad)
        for d in hol:
            ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), ymin=0, ymax=0.035,
                       color=HOLIDAY, lw=0, zorder=5)
        width = ((f["upper"] - f["lower"]) / f["forecast"]).median() * 100
        ax.text(0.99, 0.97, f"width {width:.0f}%", transform=ax.transAxes, ha="right", va="top",
                color=MUTED, fontsize=8)
        ax.set_title(s.replace("Express Rail Link", "XRL").replace(" | ", " · "), color=TEXT)
        kfmt(ax)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.SU))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    order = [1, 2, 0]
    if len(hol):
        handles.append(plt.Rectangle((0, 0), 1, 1, color=HOLIDAY))
        labels.append("Holiday (CN 3+ day block / HK)")
        order.append(3)
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right",
               ncol=4, frameon=False, bbox_to_anchor=(1, 1.0))
    fig.suptitle(f"Forecast from {origin.date()}: days 1-15 with the 70% interval, after "
                 f"{args.weeks} weeks of actuals (dashed line = origin)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = Path("reports/figures") / f"interval_{origin.date()}.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
