"""Forecast vs actual charts for the validated models (XGBoost, Hyper-Tree-AR, ETSformer).

For each series, one PNG with a panel per model: the actual daily arrivals and the model's
forecasts from the 52 weekly rolling-origin folds. Origins are Saturdays one week apart, so the
forecasts for days 2-8 of every fold join into one continuous line (likewise days 9-15).
Holidays (Mainland 3+ day blocks and Hong Kong general holidays) are shaded.

Run from the repository root after validate_xgb, validate_hypertree and validate_etsformer:
    python -m scripts.plot_forecasts [--window 2-8|9-15]
Output: reports/figures/forecasts_<window>/<series>.png and an overview of all 20 series.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tfc.calendar import build_calendar

MODELS = [("xgb", "XGBoost", "#257de0"), ("hypertree", "Hyper-Tree-AR", "#f47230"),
          ("etsformer", "ETSformer", "#00b894")]
TEXT, MUTED, GRID, HOLIDAY = "#191919", "#666666", "#e6e6e6", "#f3e7c9"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": MUTED,
    "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 8.5,
    "figure.dpi": 110, "savefig.dpi": 120, "savefig.bbox": "tight",
})


def load(window):
    lo, hi = window
    b = pd.read_csv("reports/validation_predictions.csv", parse_dates=["origin", "target_date"])
    for name in ["hypertree", "etsformer"]:
        o = pd.read_csv(f"reports/validation_predictions_{name}.csv", parse_dates=["origin", "target_date"])
        b = b.merge(o, on=["origin", "target_date", "series"])
    return b[b["h"].between(lo, hi)]


def mase(frame, col):
    g = frame.assign(e=(frame[col] - frame["y"]).abs()).groupby("origin")
    return (g["e"].mean() / g["scale7"].first()).mean()


def shade(ax, holidays):
    for d in holidays:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color=HOLIDAY, lw=0, zorder=0)


def kfmt(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="2-8", choices=["2-8", "9-15"])
    args = ap.parse_args()
    window = tuple(int(x) for x in args.window.split("-"))
    df = load(window)
    out = Path(f"reports/figures/forecasts_{args.window.replace('-', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    cal = build_calendar(df["target_date"].min(), df["target_date"].max())
    holidays = cal.index[(cal["cn_long_block"] == 1) | (cal["hk_holiday"] == 1)]
    actual_all = df.groupby(["series", "target_date"])["y"].first()
    series = sorted(df["series"].unique())

    for s in series:
        x = df[df["series"] == s].sort_values("target_date")
        actual = actual_all[s]
        ymax = max(actual.max(), *(x[m].max() for m, _, _ in MODELS)) * 1.05
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True, sharey=True)
        for ax, (col, name, color) in zip(axes, MODELS):
            shade(ax, holidays)
            ax.plot(actual.index, actual.values, color=TEXT, lw=0.9, alpha=0.85, label="Actual")
            ax.plot(x["target_date"], x[col], color=color, lw=1.6, label=name)
            ax.set_title(f"{name}   MASE {mase(x, col):.3f}", color=TEXT)
            ax.set_ylim(0, ymax)
            kfmt(ax)
            ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.suptitle(f"{s}: forecast vs actual, forecast days {args.window} "
                     f"(52 weekly origins; shaded = holidays)", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fname = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
        fig.savefig(out / f"{fname}.png")
        plt.close(fig)

    # Overview: every series in one grid, all three models over the actual, with each model's MASE.
    fig, axes = plt.subplots(5, 4, figsize=(16, 13), sharex=True)
    for ax, s in zip(axes.flat, series):
        x = df[df["series"] == s].sort_values("target_date")
        actual = actual_all[s]
        shade(ax, holidays)
        ax.plot(actual.index, actual.values, color=TEXT, lw=0.6, alpha=0.8)
        for col, name, color in MODELS:
            ax.plot(x["target_date"], x[col], color=color, lw=0.9 if col != "xgb" else 1.2,
                    alpha=1 if col == "xgb" else 0.75)
        ax.set_ylim(0)
        kfmt(ax)
        ax.set_title(s.replace("Express Rail Link West Kowloon", "XRL West Kowloon"), fontsize=8.5)
        ax.text(0.99, 0.02, "  ".join(f"{n[:3] if n != 'Hyper-Tree-AR' else 'HT'} {mase(x, c):.2f}"
                                      for c, n, _ in MODELS),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    handles = [plt.Line2D([], [], color=TEXT, lw=1, label="Actual")] + \
        [plt.Line2D([], [], color=c, lw=1.6, label=n) for _, n, c in MODELS]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Forecast vs actual, all 20 series, forecast days {args.window} (MASE, 7-day naive scale)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "00_overview.png")
    plt.close(fig)
    print(f"wrote {len(series) + 1} figures to {out}")


if __name__ == "__main__":
    main()
