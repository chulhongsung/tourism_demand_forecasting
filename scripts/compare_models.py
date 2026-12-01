"""Compare the XGBoost and neural (N-BEATS / N-HiTS) rolling-origin validations on the same folds.

Run from the repository root after validate_xgb and validate_nn:  python -m scripts.compare_models
"""
import pandas as pd

SCORED = range(2, 16)


def main():
    xgb = pd.read_csv("reports/validation_predictions.csv", parse_dates=["origin", "target_date"])
    nn = pd.read_csv("reports/validation_predictions_nn.csv", parse_dates=["origin", "target_date"])
    df = xgb.merge(nn, on=["origin", "target_date", "series"], how="inner")
    assert len(df) == len(xgb), (len(df), len(xgb))
    df["ens_xgb_nhits_cal"] = df[["xgb", "nhits_cal"]].mean(axis=1)
    df["ens_all4"] = df[["xgb", "nbeats", "nhits", "nhits_cal"]].mean(axis=1)
    models = ["xgb", "nbeats", "nhits", "nhits_cal", "ens_xgb_nhits_cal", "ens_all4", "median4", "snaive"]

    s = df[df["h"].isin(SCORED) & df["y"].notna()].copy()
    for m in models:
        s[f"ae_{m}"] = (s[m] - s["y"]).abs()
    ae = [f"ae_{m}" for m in models]
    g = s.groupby(["origin", "series"])
    per7 = g[ae].mean().div(g["scale7"].first(), axis=0)
    per1 = g[ae].mean().div(g["scale1"].first(), axis=0)
    per7.columns = per1.columns = models

    overall = pd.DataFrame({
        "MASE (naive-1)": per1.mean(), "MASE (naive-7)": per7.mean(),
        "MAE": s[ae].mean().values, "WAPE %": (s[ae].sum() / s["y"].sum() * 100).values,
    }, index=models)
    by_origin = per7.groupby("origin").mean()
    overall["folds beating xgb"] = [(by_origin[m] < by_origin["xgb"]).sum() for m in models]
    pd.set_option("display.width", 200)
    print(f"=== Overall, days 2-15, {s['origin'].nunique()} origins x {s['series'].nunique()} series ===")
    print(overall.round(3).to_string())

    hol = s.assign(day=lambda x: (x["cn_long_block"] == 1) | (x["hk_holiday"] == 1))
    sc = {m: hol[f"ae_{m}"] / hol["scale7"] for m in models}
    split = pd.DataFrame(sc).groupby(hol["day"].map({True: "holiday day", False: "ordinary day"})).mean()
    print("\n=== Scaled abs error (naive-7) on holiday vs ordinary target days ===")
    print(split.round(3).to_string())

    by_series = per7.groupby("series").mean()
    print("\n=== MASE (naive-7) by series ===")
    print(by_series.round(3).to_string())

    by_h = pd.DataFrame(sc).groupby(hol["h"]).mean()
    print("\n=== Scaled abs error (naive-7) by horizon ===")
    print(by_h.round(3).T.to_string())

    overall.round(4).to_csv("reports/compare_overall.csv")
    by_series.round(4).to_csv("reports/compare_by_series.csv")
    by_origin.round(4).to_csv("reports/compare_by_origin.csv")
    split.round(4).to_csv("reports/compare_holiday_split.csv")


if __name__ == "__main__":
    main()
