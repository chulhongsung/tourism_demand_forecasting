"""Exploratory charts and summary tables for the TFC III pre-training data.

Run from the repository root:  python -m scripts.eda
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfc.calendar import CNY_DATES, build_calendar
from tfc.data import load_wide

OUT = Path("reports/figures")
BLUE, ORANGE = "#257de0", "#f47230"
YEAR_BLUES = {2023: "#84b9f3", 2024: "#338ced", 2025: "#1b64be", 2026: "#0e3d7e"}  # ordinal ramp, old -> new
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": MUTED,
    "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
    "lines.linewidth": 1.6, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def thousands(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k" if abs(v) >= 1000 else f"{v:.0f}")


def by_origin(wide):
    return pd.DataFrame({o: wide[[c for c in wide if c.endswith(o)]].sum(axis=1, min_count=1)
                         for o in ("Mainland", "Other")})


def fig_totals(wide):
    tot = by_origin(wide)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, (name, color) in zip(axes, (("Mainland", BLUE), ("Other", ORANGE))):
        ax.plot(tot.index, tot[name], color=color, linewidth=0.6, alpha=0.45)
        ax.plot(tot.index, tot[name].rolling(7, center=True).mean(), color=color, linewidth=1.8)
        ax.set_title(f"{name} visitors, all 10 control points (thin: daily, thick: 7-day mean)")
        ax.set_ylim(0)
        thousands(ax)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.savefig(OUT / "01_totals_by_origin.png")
    plt.close(fig)


def fig_small_multiples(wide):
    fig, axes = plt.subplots(5, 4, figsize=(14, 11), sharex=True)
    points = list(dict.fromkeys(c.split(" | ")[0] for c in wide))
    for i, cp in enumerate(points):
        for j, (origin, color) in enumerate((("Mainland", BLUE), ("Other", ORANGE))):
            ax = axes[i // 2, (i % 2) * 2 + j]
            s = wide[f"{cp} | {origin}"]
            ax.plot(s.index, s, color=color, linewidth=0.5, alpha=0.4)
            ax.plot(s.index, s.rolling(7, center=True).mean(), color=color, linewidth=1.4)
            ax.set_title(f"{cp} - {origin}", fontsize=9)
            ax.set_ylim(0)
            thousands(ax)
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Daily arrivals by series (blue: Mainland, orange: Other; each panel has its own scale)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_series_small_multiples.png")
    plt.close(fig)


def fig_weekday(wide):
    recent = wide.loc["2026-01-01":]
    ratio = (recent.groupby(recent.index.dayofweek).mean() / recent.mean()).T
    ratio.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    im = ax.imshow(ratio.values, cmap="RdBu_r", vmin=0.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(7), ratio.columns)
    ax.set_yticks(range(len(ratio)), ratio.index)
    ax.grid(False)
    for (r, c), v in np.ndenumerate(ratio.values):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v - 1) > 0.3 else TEXT)
    ax.set_title("Weekday profile in 2026: mean arrivals on each weekday / overall mean")
    fig.colorbar(im, ax=ax, shrink=0.6, label="ratio to the series mean")
    fig.savefig(OUT / "03_weekday_profile.png")
    plt.close(fig)
    return ratio


def fig_holiday_windows(wide):
    tot = by_origin(wide)
    windows = [
        ("Chinese New Year (day 0 = Lunar New Year's Day)", "Mainland", {d.year: d for d in CNY_DATES if d.year <= 2026}),
        ("National Day (day 0 = 1 October)", "Mainland", {y: pd.Timestamp(y, 10, 1) for y in (2023, 2024, 2025, 2026)}),
        ("Labour Day (day 0 = 1 May)", "Mainland", {y: pd.Timestamp(y, 5, 1) for y in (2023, 2024, 2025, 2026)}),
        ("Christmas (day 0 = 25 December)", "Other", {y: pd.Timestamp(y, 12, 25) for y in (2023, 2024, 2025)}),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    rel = np.arange(-14, 22)
    for ax, (title, origin, anchors) in zip(axes.ravel(), windows):
        for year, anchor in anchors.items():
            days = anchor + pd.to_timedelta(rel, unit="D")
            ax.plot(rel, tot[origin].reindex(days).values, color=YEAR_BLUES[year], label=str(year),
                    linewidth=2 if year == max(anchors) else 1.4)
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{origin} visitors around {title}", fontsize=10)
        ax.set_xlabel("days from day 0")
        ax.set_ylim(0)
        thousands(ax)
        ax.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0), borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "04_holiday_windows.png")
    plt.close(fig)


def summary_table(wide):
    recent = wide.loc["2026-01-01":]
    yearly = wide.groupby(wide.index.year).mean()
    out = pd.DataFrame({
        "first_obs": wide.apply(lambda s: s.first_valid_index().date()),
        "mean_2026": recent.mean().round(0),
        "share_2026_%": (recent.sum() / recent.sum().sum() * 100).round(2),
        "growth_26_vs_25_%": ((yearly.loc[2026] / yearly.loc[2025] - 1) * 100).round(1),
        "cv_2026": (recent.std() / recent.mean()).round(2),
        "zero_days": (wide == 0).sum(),
        "naive1_mae": wide.diff(1).abs().mean().round(0),
        "naive7_mae": wide.diff(7).abs().mean().round(0),
    })
    return out


def holiday_uplift(wide):
    """Mean arrivals on Mainland long-holiday days / on ordinary days, 2024 onwards."""
    cal = build_calendar(wide.index[0], wide.index[-1])
    recent = wide.loc["2024-01-01":]
    long_block = cal.loc[recent.index, "cn_long_block"] == 1
    hk_hol = cal.loc[recent.index, "hk_holiday"] == 1
    ordinary = ~long_block & ~hk_hol
    return pd.DataFrame({
        "cn_long_holiday": (recent[long_block].mean() / recent[ordinary].mean()).round(2),
        "hk_holiday_only": (recent[hk_hol & ~long_block].mean() / recent[ordinary].mean()).round(2),
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wide = load_wide()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    fig_totals(wide)
    fig_small_multiples(wide)
    weekday = fig_weekday(wide)
    fig_holiday_windows(wide)
    table = summary_table(wide).join(holiday_uplift(wide))
    table.to_csv("reports/eda_summary.csv")
    print(f"{len(wide)} days, {wide.index[0].date()} to {wide.index[-1].date()}, {wide.shape[1]} series")
    print(table.to_string())
    print("\nWeekday profile 2026 (ratio to series mean):")
    print(weekday.round(2).to_string())


if __name__ == "__main__":
    main()
