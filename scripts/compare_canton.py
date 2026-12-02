"""Compare XGBoost runs with and without Canton Fair features.

Reports MASE (7-day naive scale) over all scored days, over target days in the competition's
season (December to April), and over the Canton Fair window (from 7 days before a session to
6 days after its last phase, i.e. cf_session_day -7..27), for all series and for the 'Other' series only.

Run from the repository root:  python -m scripts.compare_canton BASE_TAG:VARIANT_TAG [...]
('base' is the default run, reports/validation_predictions.csv)
"""
import sys

import pandas as pd

from tfc.calendar import canton_calendar

SCORED = range(2, 16)


def load(tag):
    suffix = "" if tag in ("", "base") else f"_{tag}"
    p = pd.read_csv(f"reports/validation_predictions{suffix}.csv", parse_dates=["origin", "target_date"])
    p = p[p["h"].isin(SCORED) & p["y"].notna()].copy()
    p["ae"] = (p["xgb"] - p["y"]).abs()
    return p


def mase(p, mask):
    q = p[mask]
    if q.empty:
        return float("nan"), 0
    g = q.groupby(["origin", "series"])
    return (g["ae"].mean() / g["scale7"].first()).mean(), len(q)


def main():
    pairs = [a.split(":") for a in sys.argv[1:]] or [["base", "canton"]]
    rows = []
    for base_tag, var_tag in pairs:
        b, v = load(base_tag), load(var_tag)
        cf = canton_calendar(b["target_date"].min(), b["target_date"].max())
        window = cf["cf_session_day"].notna()  # 7 days before the first phase to 6 days after the last
        for p in (b, v):
            p["season"] = p["target_date"].dt.month.isin([12, 1, 2, 3, 4])
            p["canton"] = p["target_date"].map(window).fillna(False).astype(bool)
            p["other"] = p["series"].str.endswith("Other")
        for name, fn in [("all days", lambda p: p["h"] > 0),
                         ("Dec-Apr targets", lambda p: p["season"]),
                         ("Canton window", lambda p: p["canton"]),
                         ("Canton window, Other series", lambda p: p["canton"] & p["other"]),
                         ("Dec-Apr, Canton window", lambda p: p["season"] & p["canton"]),
                         ("outside Canton window", lambda p: ~p["canton"])]:
            mb, n = mase(b, fn(b))
            mv, _ = mase(v, fn(v))
            rows.append({"runs": f"{base_tag} -> {var_tag}", "subset": name, "rows": n,
                         "base": mb, "variant": mv, "change %": (mv / mb - 1) * 100 if mb == mb else float("nan")})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
