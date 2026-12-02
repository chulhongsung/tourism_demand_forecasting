"""Score every validated model on one evaluation period (target dates), from the saved predictions.

Uses the 2025-26 rolling-origin runs (52 weekly origins, 2025-11-22 .. 2026-11-14) and keeps the
scored days (2-15) whose target date lies in [--start, --end]. MASE is computed per (origin,
series) over those days and averaged, as in the validation scripts.

Run from the repository root:
    python -m scripts.evaluate_period [--start 2025-12-01] [--end 2026-04-30]
Writes reports/evaluation_<start>_<end>.csv (overall) and ..._by_month.csv / ..._by_series.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from tfc.calendar import canton_calendar

ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
# name -> (file tag, column) for the 2025-26 season; '' is the default XGBoost run
RUNS = {
    "XGBoost": ("", "xgb"),
    "XGBoost + holiday analog": ("analog", "xgb"),
    "XGBoost + holiday weight 3": ("w3", "xgb"),
    "XGBoost + Fourier": ("fourier", "xgb"),
    "XGBoost + Canton (all series)": ("canton", "xgb"),
    "XGBoost + Canton (Other only)": ("canton_other", "xgb"),
    "LightGBM": ("lgbm", "xgb"),
    "LightGBM + Fourier": ("lgbm_fourier", "xgb"),
    "LightGBM + Canton (all series)": ("lgbm_canton", "xgb"),
    "LightGBM + Canton (Other only)": ("lgbm_canton_other", "xgb"),
    "XGBoost + year-end": ("ye", "xgb"),
    "XGBoost + HK general holidays": ("hkgen", "xgb"),
    "XGBoost + year-end + HK general": ("yehk", "xgb"),
    "LightGBM + year-end + HK general": ("lgbm_yehk", "xgb"),
    "Theta": ("theta", "xgb"),
    "Hyper-Tree-AR": ("hypertree", "hypertree"),
    "ETSformer": ("etsformer", "etsformer"),
    "Same weekday, median of 4 weeks": ("", "median4"),
    "Seasonal naive (7 days)": ("", "snaive"),
}
ORDER = ["Recommended: XGB+LGBM average, both routed", "XGBoost, routed", "LightGBM, routed",
         "XGBoost + LightGBM average", "Recommended, year-end + HK general (XGB+LGBM, routed)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-12-01")
    ap.add_argument("--end", default="2026-04-30")
    args = ap.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    key = ["origin", "target_date", "series"]
    base = pd.read_csv("reports/validation_predictions.csv", parse_dates=["origin", "target_date"])
    base = base[base["h"].between(2, 15) & base["y"].notna()
                & base["target_date"].between(start, end)].set_index(key).sort_index()
    preds = pd.DataFrame(index=base.index)
    for name, (tag, col) in RUNS.items():
        if tag in ("", None) and col in base:
            preds[name] = base[col]
            continue
        f = pd.read_csv(f"reports/validation_predictions_{tag}.csv", parse_dates=["origin", "target_date"])
        preds[name] = f.set_index(key)[col].reindex(base.index)

    dates = base.index.get_level_values("target_date")
    cf = canton_calendar(dates.min(), dates.max())
    routed = dates.map(cf["cf_session_day"].notna()).values.astype(bool) \
        & base.index.get_level_values("series").isin(ROUTED)
    preds["XGBoost, routed"] = preds["XGBoost"].where(~routed, preds["XGBoost + Canton (Other only)"])
    preds["LightGBM, routed"] = preds["LightGBM"].where(~routed, preds["LightGBM + Canton (Other only)"])
    preds["XGBoost + LightGBM average"] = (preds["XGBoost"] + preds["LightGBM"]) / 2
    preds[ORDER[0]] = (preds["XGBoost, routed"] + preds["LightGBM, routed"]) / 2
    preds[ORDER[4]] = (preds["XGBoost + year-end + HK general"].where(~routed, preds["XGBoost + Canton (Other only)"])
                       + preds["LightGBM + year-end + HK general"].where(~routed, preds["LightGBM + Canton (Other only)"])) / 2
    preds = preds[ORDER + list(RUNS)]

    ae = preds.sub(base["y"], axis=0).abs()
    holiday = ((base["cn_long_block"] == 1) | (base["hk_holiday"] == 1)).values

    def mase(mask=None, by=None):
        a = ae if mask is None else ae[mask]
        s = base["scale7"] if mask is None else base["scale7"][mask]
        g = a.groupby(level=["origin", "series"])
        per = g.mean().div(s.groupby(level=["origin", "series"]).first(), axis=0)
        return per.mean() if by is None else per.groupby(level=by).mean()

    s1 = base["scale1"].groupby(level=["origin", "series"]).first()
    overall = pd.DataFrame({
        "MASE (naive-7)": mase(),
        "MASE (naive-1)": ae.groupby(level=["origin", "series"]).mean().div(s1, axis=0).mean(),
        "WAPE %": ae.sum() / base["y"].sum() * 100,
        "ordinary days": mase(~holiday),
        "holidays": mase(holiday),
    })
    overall["vs XGBoost %"] = (overall["MASE (naive-7)"] / overall.loc["XGBoost", "MASE (naive-7)"] - 1) * 100
    month = dates.to_period("M")
    by_month = pd.DataFrame({str(m): mase(month == m) for m in sorted(month.unique())}).T
    by_series = mase(by="series")
    by_day = ae.groupby(level="target_date").sum().div(
        base["scale7"].groupby(level="target_date").sum(), axis=0)  # summed abs error / summed scale

    pd.set_option("display.width", 220)
    print(f"Evaluation period {start.date()} .. {end.date()}: {base.index.get_level_values('origin').nunique()} "
          f"origins, {len(base)} scored (origin, day, series) rows, {holiday.mean() * 100:.1f}% on holidays\n")
    print(overall.round(3).to_string())
    print("\n=== MASE (naive-7) by target month ===")
    print(by_month[ORDER[:1] + ["XGBoost", "LightGBM", "Hyper-Tree-AR", "ETSformer", "Seasonal naive (7 days)"]]
          .round(3).to_string())
    print("\n=== MASE (naive-7) by series ===")
    print(by_series[ORDER[:1] + ["XGBoost", "LightGBM", "Hyper-Tree-AR", "ETSformer"]].round(3).to_string())
    show = ORDER[:1] + [ORDER[4], "XGBoost", "LightGBM", "XGBoost + year-end + HK general", "Theta"]
    print("\n=== Scaled abs error (sum of abs errors / sum of naive-7 scales) by target date ===")
    print(by_day[show].round(3).to_string())
    stem = f"reports/evaluation_{start.date()}_{end.date()}"
    overall.round(6).to_csv(f"{stem}.csv")
    by_month.round(6).to_csv(f"{stem}_by_month.csv")
    by_series.round(6).to_csv(f"{stem}_by_series.csv")
    by_day.round(6).to_csv(f"{stem}_by_day.csv")


if __name__ == "__main__":
    main()
