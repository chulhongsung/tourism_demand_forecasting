"""Score Hyper-Tree-AR against XGBoost and the naive baselines on the same folds.

Run from the repository root after validate_xgb and validate_hypertree:
    python -m scripts.compare_hypertree [--tag TAG]
"""
import argparse

import pandas as pd

SCORED = range(2, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    base = pd.read_csv("reports/validation_predictions.csv", parse_dates=["origin", "target_date"])
    ht = pd.read_csv(f"reports/validation_predictions_hypertree{suffix}.csv", parse_dates=["origin", "target_date"])
    df = base.merge(ht, on=["origin", "target_date", "series"], how="inner")
    df["mean_xgb_hypertree"] = df[["xgb", "hypertree"]].mean(axis=1)
    models = ["xgb", "hypertree", "mean_xgb_hypertree", "median4", "snaive"]

    s = df[df["h"].isin(SCORED) & df["y"].notna()].copy()
    for m in models:
        s[f"ae_{m}"] = (s[m] - s["y"]).abs()
    ae = [f"ae_{m}" for m in models]
    g = s.groupby(["origin", "series"])
    per7 = g[ae].mean().div(g["scale7"].first(), axis=0)
    per1 = g[ae].mean().div(g["scale1"].first(), axis=0)
    per7.columns = per1.columns = models
    by_origin = per7.groupby("origin").mean()
    hol = (s["cn_long_block"] == 1) | (s["hk_holiday"] == 1)
    scaled = pd.DataFrame({m: s[f"ae_{m}"] / s["scale7"] for m in models})

    overall = pd.DataFrame({
        "MASE (naive-7)": per7.mean(), "MASE (naive-1)": per1.mean(),
        "WAPE %": (s[ae].sum() / s["y"].sum() * 100).values,
        "ordinary day": scaled[~hol].mean(), "holiday day": scaled[hol].mean(),
        "folds beating xgb": [(by_origin[m] < by_origin["xgb"]).sum() for m in models],
    }, index=models)
    pd.set_option("display.width", 200)
    print(f"=== days 2-15, {s['origin'].nunique()} origins x {s['series'].nunique()} series ===")
    print(overall.round(3).to_string())
    print("\n=== MASE (naive-7) by series ===")
    print(per7.groupby("series").mean().round(3).to_string())
    print("\n=== Scaled abs error (naive-7) by horizon ===")
    print(scaled.groupby(s["h"]).mean().round(3).T.to_string())
    overall.round(4).to_csv(f"reports/compare_hypertree_overall{suffix}.csv")
    per7.groupby("series").mean().round(4).to_csv(f"reports/compare_hypertree_by_series{suffix}.csv")
    by_origin.round(4).to_csv(f"reports/compare_hypertree_by_origin{suffix}.csv")


if __name__ == "__main__":
    main()
