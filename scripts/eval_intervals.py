"""70% prediction intervals (15% / 85%) from past out-of-sample errors of saved validation forecasts.

The point forecast is the recommended pipeline (XGB + LGBM average, each routed to its Canton Fair 'Other'
run for XRL / Shenzhen Bay 'Other' in fair windows), built from the three season runs of each model.
At each origin the interval uses only errors whose target day is already observed (target_date <= origin),
from earlier origins of any season, optionally within the last WINDOW days. Errors are on the log1p scale:
log1p(y) - log1p(pred), so intervals are multiplicative. Origins with fewer than 4 earlier origins are skipped.

Groups: 'h' (horizon), 'h+market', 'h+market+hol' (target day in a Mainland long block or HK holiday; cells
with fewer than 40 errors fall back to h+market).
Scores, per season, all days and December-April: coverage (target 0.70), share below / above, mean width and
Winkler score, both divided by the 7-day naive MAE and averaged per (origin, series) like MASE.

Run from the repository root:
    python -m scripts.eval_intervals --xgb-run gp_tuned --lgbm-run gp_lgbm_tuned --window 365
The runs need reports/validation_predictions_<prefix><run>[_canton_other].csv for the three season prefixes.
"""
import argparse

import numpy as np
import pandas as pd

from tfc.calendar import build_calendar, canton_calendar

ALPHA = 0.3
MIN_N = 40
SEASONS = {"2025-26": "", "2024-25": "s2425_", "2023-24": "s2324_"}
ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
GROUPS = {"h": ["h"], "h+market": ["h", "market"], "h+market+hol": ["h", "market", "hol"]}


def load(tag):
    p = pd.read_csv(f"reports/validation_predictions_{tag}.csv", parse_dates=["origin", "target_date"])
    p = p[p["h"].between(2, 15) & p["y"].notna()]
    return p.set_index(["origin", "target_date", "series"]).sort_index()


def route(run):
    p = load(run).copy()
    c = load(run + "_canton_other").reindex(p.index)
    dates = p.index.get_level_values("target_date")
    cf = canton_calendar(dates.min(), dates.max())
    sel = dates.map(cf["cf_session_day"].notna()).values.astype(bool) & p.index.get_level_values("series").isin(ROUTED)
    p.loc[sel, "xgb"] = c.loc[sel, "xgb"].values
    return p


def pipeline(prefix, xgb_run, lgbm_run):
    a, b = route(prefix + xgb_run), route(prefix + lgbm_run)
    a["xgb"] = (a["xgb"] + b["xgb"].reindex(a.index)) / 2
    return a.reset_index()


def intervals(p, group="h", window=None):
    p = p.copy()
    p["err"] = np.log1p(p["y"]) - np.log1p(p["xgb"].clip(lower=0))
    p["market"] = p["series"].str.split(" | ", regex=False).str[1]
    cal = build_calendar(p["target_date"].min(), p["target_date"].max())
    hol = ((cal["cn_long_block"] == 1) | (cal["hk_holiday"] == 1)).astype(int)
    p["hol"] = p["target_date"].map(hol).values
    keys = GROUPS[group]
    lo_q, hi_q = ALPHA / 2, 1 - ALPHA / 2
    out = []
    for o in sorted(p["origin"].unique()):
        cur = p[p["origin"] == o].copy()
        past = p[(p["origin"] < o) & (p["target_date"] <= o)]
        if window:
            past = past[past["target_date"] > o - pd.Timedelta(days=window)]
        if past["origin"].nunique() < 4:
            continue
        q = past.groupby(keys)["err"].quantile([lo_q, hi_q]).unstack()
        q.columns = ["qlo", "qhi"]
        cur = cur.join(q.join(past.groupby(keys).size().rename("n")), on=keys)
        if group == "h+market+hol":
            fb = past.groupby(["h", "market"])["err"].quantile([lo_q, hi_q]).unstack()
            fb.columns = ["flo", "fhi"]
            cur = cur.join(fb, on=["h", "market"])
            small = cur["n"].isna() | (cur["n"] < MIN_N)
            cur.loc[small, ["qlo", "qhi"]] = cur.loc[small, ["flo", "fhi"]].values
        base = np.log1p(cur["xgb"].clip(lower=0))
        cur["lo"] = np.expm1(base + cur["qlo"]).clip(lower=0)
        cur["hi"] = np.expm1(base + cur["qhi"])
        out.append(cur)
    return pd.concat(out)


def score(d):
    y, lo, hi = d["y"], d["lo"], d["hi"]
    wink = (hi - lo) + (2 / ALPHA) * ((lo - y).clip(lower=0) + (y - hi).clip(lower=0))
    d = d.assign(wid=(hi - lo) / d["scale7"], wink=wink / d["scale7"])
    g = d.groupby(["origin", "series"])
    return pd.Series({"coverage": ((y >= lo) & (y <= hi)).mean(), "below": (y < lo).mean(),
                      "above": (y > hi).mean(), "width": g["wid"].mean().mean(),
                      "winkler": g["wink"].mean().mean(), "origins": d["origin"].nunique()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xgb-run", default="gp_tuned")
    ap.add_argument("--lgbm-run", default="gp_lgbm_tuned")
    ap.add_argument("--group", default="h", choices=list(GROUPS))
    ap.add_argument("--window", type=int, default=365, help="days of past errors to use (0 = all)")
    ap.add_argument("--out", help="optional CSV of the intervals")
    args = ap.parse_args()

    seasons = {s: pipeline(pre, args.xgb_run, args.lgbm_run) for s, pre in SEASONS.items()}
    iv = intervals(pd.concat(seasons.values()), args.group, args.window or None)
    iv["season"] = iv["origin"].map({o: s for s, p in seasons.items() for o in p["origin"].unique()})
    rows = []
    for s in SEASONS:
        d = iv[iv["season"] == s]
        dec = d[d["target_date"].dt.month.isin([12, 1, 2, 3, 4])]
        rows.append(dict(season=s, scope="all days", **score(d)))
        rows.append(dict(season=s, scope="Dec-Apr", **score(dec)))
        for (m, h), x in dec.groupby(["market", "hol"]):
            rows.append(dict(season=s, scope=f"Dec-Apr {m} {'holiday' if h else 'ordinary'}", **score(x)))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    if args.out:
        iv.drop(columns=["err"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
