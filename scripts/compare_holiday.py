"""Compare XGBoost validation runs on holiday, near-holiday and ordinary target days.

Run from the repository root:  python -m scripts.compare_holiday TAG [TAG ...]
('' or 'base' is the default run, reports/validation_predictions.csv)
"""
import sys

import pandas as pd

from tfc.calendar import build_calendar

SCORED = range(2, 16)
NAMES = {0: "-", 1: "New Year", 2: "Spring Festival", 3: "Tomb-sweeping", 4: "Labour Day",
         5: "Dragon Boat", 6: "Mid-autumn", 7: "National Day"}


def load(tag):
    suffix = "" if tag in ("", "base") else f"_{tag}"
    p = pd.read_csv(f"reports/validation_predictions{suffix}.csv", parse_dates=["origin", "target_date"])
    return p[p["h"].isin(SCORED) & p["y"].notna()].copy()


def main():
    tags = sys.argv[1:] or ["base"]
    runs = {t: load(t) for t in tags}
    s = runs[tags[0]]
    cal = build_calendar(s["target_date"].min(), s["target_date"].max())
    s = s.join(cal[["cn_holiday_code", "cn_days_to_long", "cn_days_since_long"]], on="target_date")
    hol = (s["cn_long_block"] == 1) | (s["hk_holiday"] == 1)
    near = ~hol & ((s["cn_days_to_long"] <= 3) | (s["cn_days_since_long"] <= 3))
    kind = pd.Series("ordinary", index=s.index).mask(near, "near holiday (±3d)").mask(hol, "holiday")
    hname = s["cn_holiday_code"].map(NAMES).where(s["cn_long_block"] == 1, "HK only").where(hol)

    rows, by_name = {}, {}
    for t, r in runs.items():
        r = r.set_index(["origin", "target_date", "series"]).reindex(
            s.set_index(["origin", "target_date", "series"]).index).reset_index()
        e = (r["xgb"] - r["y"]).abs()
        g = pd.DataFrame({"origin": r["origin"], "series": r["series"], "e": e, "scale": r["scale7"]})
        per = g.groupby(["origin", "series"])["e"].mean() / g.groupby(["origin", "series"])["scale"].first()
        scaled = (e / r["scale7"]).values
        rows[t or "base"] = {"MASE (naive-7)": per.mean(),
                             **pd.Series(scaled, index=s.index).groupby(kind).mean().to_dict()}
        by_name[t or "base"] = pd.Series(scaled, index=s.index).groupby(hname).mean()
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).T[["MASE (naive-7)", "ordinary", "near holiday (±3d)", "holiday"]].round(3).to_string())
    print("\n=== scaled abs error by holiday ===")
    print(pd.DataFrame(by_name).round(3).to_string())


if __name__ == "__main__":
    main()
