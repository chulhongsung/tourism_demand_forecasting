"""Score a single-origin rehearsal of a competition round, over several seeds.

Round 1 of TFC III forecasts 2026-12-14 .. 12-28 from data up to Sunday 2026-12-13. The same-weekday
rehearsal one year earlier is origin Sunday 2025-12-14, forecasting 2025-12-15 .. 12-29 and scored on
days 2-15 (2025-12-16 .. 12-29). The runs are made with

    python -m scripts.validate_xgb --last-origin 2025-12-14 --folds 1 --seed S [options] --tag r1_<config>_s<S>
    python -m scripts.validate_theta --base r1_xgb_s0 --tag theta

and this script reports MASE (naive-7 and naive-1 scales) per configuration as the mean over seeds with
the min-max range, plus the two-model averages (XGBoost + LightGBM) seed by seed.

Run from the repository root:  python -m scripts.evaluate_round_analog [--prefix r1] [--seeds 0,1,2]
"""
import argparse

import numpy as np
import pandas as pd

KEY = ["origin", "target_date", "series"]
CONFIGS = {"XGBoost": "xgb", "LightGBM": "lgbm", "XGBoost + year-end + HK general": "xgb_yehk",
           "LightGBM + year-end + HK general": "lgbm_yehk", "XGBoost + holiday analog": "xgb_analog"}
AVERAGES = {"Recommended: XGBoost + LightGBM average": ("xgb", "lgbm"),
            "Recommended, year-end + HK general": ("xgb_yehk", "lgbm_yehk"),
            "XGBoost + LightGBM, both year-end + HK general, + XGBoost analog (1/3 each)": None}


def load(tag):
    p = pd.read_csv(f"reports/validation_predictions_{tag}.csv", parse_dates=["origin", "target_date"])
    return p[p["h"].between(2, 15)].set_index(KEY).sort_index()


def scores(pred, base):
    ae = (pred - base["y"]).abs()
    g = ae.groupby(level="series").mean()
    return {"MASE (naive-7)": (g / base["scale7"].groupby(level="series").first()).mean(),
            "MASE (naive-1)": (g / base["scale1"].groupby(level="series").first()).mean(),
            "WAPE %": ae.sum() / base["y"].sum() * 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="r1")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    base = load(f"{args.prefix}_xgb_s{seeds[0]}")
    base = base[base["y"].notna()]
    runs = {(cfg, s): load(f"{args.prefix}_{cfg}_s{s}")["xgb"].reindex(base.index)
            for cfg in CONFIGS.values() for s in seeds}

    per_seed = {}
    for name, cfg in CONFIGS.items():
        per_seed[name] = {s: runs[(cfg, s)] for s in seeds}
    for name, pair in AVERAGES.items():
        if pair is None:
            per_seed[name] = {s: (runs[("xgb_yehk", s)] + runs[("lgbm_yehk", s)] + runs[("xgb_analog", s)]) / 3
                              for s in seeds}
        else:
            per_seed[name] = {s: (runs[(pair[0], s)] + runs[(pair[1], s)]) / 2 for s in seeds}
    theta = load(f"{args.prefix}_xgb_s{seeds[0]}_theta")["xgb"].reindex(base.index)
    fixed = {"Theta": theta, "Same weekday, median of 4 weeks": base["median4"],
             "Seasonal naive (7 days)": base["snaive"]}

    rows = {}
    for name, by_seed in per_seed.items():
        sc = pd.DataFrame({s: scores(p, base) for s, p in by_seed.items()})
        rows[name] = {"MASE (naive-7)": sc.loc["MASE (naive-7)"].mean(),
                      "seed min": sc.loc["MASE (naive-7)"].min(), "seed max": sc.loc["MASE (naive-7)"].max(),
                      "MASE (naive-1)": sc.loc["MASE (naive-1)"].mean(), "WAPE %": sc.loc["WAPE %"].mean()}
    for name, p in fixed.items():
        sc = scores(p, base)
        rows[name] = {**sc, "seed min": np.nan, "seed max": np.nan}
    out = pd.DataFrame(rows).T[["MASE (naive-7)", "seed min", "seed max", "MASE (naive-1)", "WAPE %"]]
    out = out.sort_values("MASE (naive-7)")

    # Seed-averaged forecasts: per series and per target day.
    mean_fc = {name: sum(by_seed.values()) / len(by_seed) for name, by_seed in per_seed.items()}
    mean_fc.update(fixed)
    show = ["Recommended: XGBoost + LightGBM average", "Recommended, year-end + HK general", "Theta"]
    by_series = pd.DataFrame({n: (mean_fc[n] - base["y"]).abs().groupby(level="series").mean()
                              / base["scale7"].groupby(level="series").first() for n in show})
    total = base["y"].groupby(level="target_date").sum()
    by_day = pd.DataFrame({"actual": total})
    for n in show:
        f = mean_fc[n].groupby(level="target_date").sum()
        by_day[n] = f
        by_day[f"{n} error %"] = (f / total - 1) * 100

    origin = base.index.get_level_values("origin")[0].date()
    dates = base.index.get_level_values("target_date")
    pd.set_option("display.width", 250)
    print(f"Origin {origin}, scored target dates {dates.min().date()} .. {dates.max().date()} (days 2-15), "
          f"{base.index.get_level_values('series').nunique()} series, seeds {seeds}")
    print("Tree models: MASE of each seed's forecast, mean over seeds (min, max).\n")
    print(out.round(3).to_string())
    print("\n=== MASE (naive-7) by series, seed-averaged forecasts ===")
    print(by_series.round(3).to_string())
    print("\n=== Sum of the 20 series by target date (seed-averaged forecasts) ===")
    print(by_day.round(0).to_string())
    stem = f"reports/evaluation_round_analog_{args.prefix}"
    out.round(6).to_csv(f"{stem}.csv")
    by_series.round(6).to_csv(f"{stem}_by_series.csv")
    by_day.round(2).to_csv(f"{stem}_by_day.csv")


if __name__ == "__main__":
    main()
