"""Score XGBoost + reconciliation against the plain 20-series XGBoost on the same folds.

Run from the repository root after validate_xgb and validate_xgb_hier:  python -m scripts.compare_hier
"""
import pandas as pd

SCORED = range(2, 16)
METHODS = ["xgb", "xgb42_base", "ols", "wls_struct", "wls_var", "mint_shrink_33", "mint_shrink"]


def main():
    base = pd.read_csv("reports/validation_predictions.csv", parse_dates=["origin", "target_date"])
    hier = pd.read_csv("reports/validation_predictions_xgb_hier.csv", parse_dates=["origin"])
    df = base.merge(hier, on=["origin", "series", "h"], how="inner")
    assert len(df) == len(base), (len(df), len(base))

    s = df[df["h"].isin(SCORED) & df["y"].notna()].copy()
    for m in METHODS:
        s[f"ae_{m}"] = (s[m] - s["y"]).abs()
    ae = [f"ae_{m}" for m in METHODS]
    g = s.groupby(["origin", "series"])
    per7 = g[ae].mean().div(g["scale7"].first(), axis=0)
    per1 = g[ae].mean().div(g["scale1"].first(), axis=0)
    per7.columns = per1.columns = METHODS
    by_origin = per7.groupby("origin").mean()

    hol = (s["cn_long_block"] == 1) | (s["hk_holiday"] == 1)
    scaled = pd.DataFrame({m: s[f"ae_{m}"] / s["scale7"] for m in METHODS})
    overall = pd.DataFrame({
        "MASE (naive-7)": per7.mean(), "MASE (naive-1)": per1.mean(),
        "WAPE %": (s[ae].sum() / s["y"].sum() * 100).values,
        "ordinary day": scaled[~hol].mean(), "holiday day": scaled[hol].mean(),
        "vs xgb %": (per7.mean() / per7.mean()["xgb"] - 1) * 100,
        "folds beating xgb": [(by_origin[m] < by_origin["xgb"]).sum() for m in METHODS],
    }, index=METHODS)
    pd.set_option("display.width", 200)
    print(f"=== Bottom 20 series, days 2-15, {s['origin'].nunique()} origins ===")
    print(overall.round(3).to_string())
    by_series = per7.groupby("series").mean()
    print("\n=== MASE (naive-7) by series ===")
    print(by_series.round(3).to_string())
    overall.round(4).to_csv("reports/compare_hier_overall.csv")
    by_series.round(4).to_csv("reports/compare_hier_by_series.csv")
    by_origin.round(4).to_csv("reports/compare_hier_by_origin.csv")


if __name__ == "__main__":
    main()
