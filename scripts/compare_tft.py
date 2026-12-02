"""Score TFT runs against the tree models and the naive baselines on the same origins.

Actuals, MASE scales (in-sample naive MAE up to each origin) and the holiday flag are computed
from the data, so origins without a tree-model run (e.g. the tuning origins) are scored too.
Tree models (XGBoost, LightGBM, the recommended routed average) are added from the saved 2025-26
validation predictions where those cover the origins.

Run from the repository root:
    python -m scripts.compare_tft TAG [TAG ...] [--start 2025-12-01 --end 2026-04-30] [--out NAME]
TAG is the suffix of reports/validation_predictions_tft_<TAG>.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tfc.calendar import build_calendar, canton_calendar
from tfc.data import load_wide

ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
KEY = ["origin", "target_date", "series"]
TREES = {"XGBoost": "", "LightGBM": "lgbm", "XGBoost canton": "canton_other",
         "LightGBM canton": "lgbm_canton_other"}


def actuals(origins, wide):
    rows = []
    for o in origins:
        hist = wide.loc[:o]
        sc = pd.DataFrame({"scale1": hist.diff(1).abs().mean(), "scale7": hist.diff(7).abs().mean()})
        last_week = wide.loc[o - pd.Timedelta(days=6): o]
        for h in range(2, 16):
            d = o + pd.Timedelta(days=h)
            if d not in wide.index:
                continue
            snaive = last_week.loc[o - pd.Timedelta(days=(-h) % 7)]
            rows.append(pd.DataFrame({"origin": o, "target_date": d, "series": wide.columns, "h": h,
                                      "y": wide.loc[d].values, "snaive": snaive.values,
                                      "scale1": sc["scale1"].values, "scale7": sc["scale7"].values}))
    return pd.concat(rows, ignore_index=True).dropna(subset=["y"]).set_index(KEY).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--start", default=None, help="first target date to score")
    ap.add_argument("--end", default=None, help="last target date to score")
    ap.add_argument("--out", default="", help="write reports/compare_tft_<OUT>*.csv")
    args = ap.parse_args()

    wide = load_wide()
    runs = {}
    for tag in args.tags:
        p = pd.read_csv(f"reports/validation_predictions_tft_{tag}.csv", parse_dates=["origin", "target_date"])
        runs[tag] = p.set_index(KEY)
    origins = sorted(set.intersection(*[set(r.index.get_level_values("origin")) for r in runs.values()]))
    base = actuals(origins, wide)
    if args.start:
        base = base[base.index.get_level_values("target_date") >= pd.Timestamp(args.start)]
    if args.end:
        base = base[base.index.get_level_values("target_date") <= pd.Timestamp(args.end)]

    preds = pd.DataFrame(index=base.index)
    for tag, r in runs.items():
        preds[f"TFT {tag}"] = r["tft"].reindex(base.index)
    have_trees = True
    for name, tag in TREES.items():
        f = Path(f"reports/validation_predictions{'_' + tag if tag else ''}.csv")
        t = pd.read_csv(f, parse_dates=["origin", "target_date"]).set_index(KEY)["xgb"].reindex(base.index)
        have_trees &= t.notna().all()
        preds[name] = t
    dates = base.index.get_level_values("target_date")
    if have_trees:
        cf = canton_calendar(dates.min(), dates.max())
        routed = dates.map(cf["cf_session_day"].notna()).values.astype(bool) \
            & base.index.get_level_values("series").isin(ROUTED)
        rec = (preds["XGBoost"].where(~routed, preds["XGBoost canton"])
               + preds["LightGBM"].where(~routed, preds["LightGBM canton"])) / 2
        preds = preds.drop(columns=["XGBoost canton", "LightGBM canton"])
        preds["Recommended (XGB+LGBM routed)"] = rec
        for tag in runs:
            preds[f"XGB + TFT {tag}"] = (preds["XGBoost"] + preds[f"TFT {tag}"]) / 2
            preds[f"Recommended + TFT {tag} (1/3 each)"] = (2 * rec + preds[f"TFT {tag}"]) / 3
    else:
        preds = preds.drop(columns=list(TREES))
        print("(tree-model predictions do not cover these origins; TFT and naive only)")
    preds["Seasonal naive (7 days)"] = base["snaive"]

    cal = build_calendar(dates.min(), dates.max())
    holiday = (dates.map(cal["cn_long_block"]).values == 1) | (dates.map(cal["hk_holiday"]).values == 1)
    ae = preds.sub(base["y"], axis=0).abs()

    def mase(mask=None, by=None, scale="scale7"):
        a, s = (ae, base[scale]) if mask is None else (ae[mask], base[scale][mask])
        per = a.groupby(level=["origin", "series"]).mean().div(s.groupby(level=["origin", "series"]).first(), axis=0)
        return per.mean() if by is None else per.groupby(level=by).mean()

    ref = "XGBoost" if have_trees else preds.columns[0]
    overall = pd.DataFrame({"MASE (naive-7)": mase(), "MASE (naive-1)": mase(scale="scale1"),
                            "WAPE %": ae.sum() / base["y"].sum() * 100,
                            "ordinary days": mase(~holiday), "holidays": mase(holiday)})
    overall[f"vs {ref} %"] = (overall["MASE (naive-7)"] / overall.loc[ref, "MASE (naive-7)"] - 1) * 100
    by_origin = mase(by="origin")
    overall[f"origins beating {ref}"] = [(by_origin[c] < by_origin[ref]).sum() for c in preds]
    month = dates.to_period("M")
    by_month = pd.DataFrame({str(m): mase(month == m) for m in sorted(month.unique())}).T
    by_series = mase(by="series")
    cov = pd.Series({tag: ((base["y"] >= r["tft_q15"].reindex(base.index))
                           & (base["y"] <= r["tft_q85"].reindex(base.index))).mean() for tag, r in runs.items()})

    pd.set_option("display.width", 250)
    print(f"{len(origins)} origins, {len(base)} scored rows (days 2-15), "
          f"target dates {dates.min().date()} .. {dates.max().date()}, {holiday.mean() * 100:.1f}% holidays\n")
    print(overall.round(3).to_string())
    print("\n=== MASE (naive-7) by target month ===")
    print(by_month.round(3).to_string())
    print("\n=== MASE (naive-7) by series ===")
    print(by_series.round(3).to_string())
    print("\n=== Share of actuals inside the TFT 15%-85% interval (nominal 70%) ===")
    print(cov.round(3).to_string())
    if args.out:
        stem = f"reports/compare_tft_{args.out}"
        overall.round(6).to_csv(f"{stem}.csv")
        by_month.round(6).to_csv(f"{stem}_by_month.csv")
        by_series.round(6).to_csv(f"{stem}_by_series.csv")


if __name__ == "__main__":
    main()
