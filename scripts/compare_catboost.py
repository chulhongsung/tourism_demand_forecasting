"""CatBoost in the final point pipeline: three seasons, from the saved validation predictions.

The CatBoost runs (hand-set and tuned with --params reports/tuning/cat_best_params.json) use the final feature set (--cal-window 3 --cal-path):
    python -m scripts.validate_xgb --model cat --cal-window 3 --cal-path --tag cat_winpath
    (and --last-origin 2025-04-26 / 2024-04-27 --folds 23 with the s2425_ / s2324_ prefixes)
No CatBoost Canton model was trained (one fit takes ~6 min on 4 cores). On XRL / Shenzhen Bay
'Other' during the Canton Fair window, CatBoost is replaced by the average of the XGBoost and
LightGBM Canton models, so every combination below routes those rows the same way.

Run from the repository root:  python -m scripts.compare_catboost
"""
from pathlib import Path

import pandas as pd

from tfc.calendar import canton_calendar

SEASONS = {"2025-26": "", "2024-25": "s2425_", "2023-24": "s2324_"}
ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
KEY = ["origin", "target_date", "series"]
# CatBoost runs: hand-set parameters, and the Optuna setting (reports/tuning/cat_best_params.json)
CAT_RUNS = {"Cat": "cat_winpath", "Cat tuned": "cat_tuned_winpath"}


def load(tag):
    p = pd.read_csv(f"reports/validation_predictions_{tag}.csv", parse_dates=["origin", "target_date"])
    p = p[p["h"].between(2, 15) & p["y"].notna()]
    return p.set_index(KEY).sort_index()


def season_preds(prefix):
    xgb = load(prefix + "tuned_winpath")
    idx = xgb.index
    get = lambda t: load(prefix + t)["xgb"].reindex(idx)
    lgb = get("lgbm_tuned_winpath")
    xgb_c, lgb_c = get("canton_other_tuned"), get("lgbm_canton_other_tuned")
    dates = idx.get_level_values("target_date")
    cf = canton_calendar(dates.min(), dates.max())
    routed = dates.map(cf["cf_session_day"].notna()).values.astype(bool) \
        & idx.get_level_values("series").isin(ROUTED)
    X = xgb["xgb"].where(~routed, xgb_c)
    L = lgb.where(~routed, lgb_c)
    cols = {"Final: XGB+LGBM": (X + L) / 2, "XGB, routed": X, "LGBM, routed": L}
    for name, tag in CAT_RUNS.items():
        if not Path(f"reports/validation_predictions_{prefix}{tag}.csv").exists():
            continue
        cat = get(tag)
        C = cat.where(~routed, (xgb_c + lgb_c) / 2)
        cols.update({
            f"{name}, routed": C,
            f"{name}, unrouted": cat,
            f"XGB+{name}": (X + C) / 2,
            f"LGBM+{name}": (L + C) / 2,
            f"XGB+LGBM+{name}": (X + L + C) / 3,
        })
    return xgb, pd.DataFrame(cols, index=idx)


def mase(base, preds, mask):
    ae = preds[mask].sub(base["y"][mask], axis=0).abs()
    g = ae.groupby(level=["origin", "series"]).mean()
    return g.div(base["scale7"][mask].groupby(level=["origin", "series"]).first(), axis=0).mean()


def main():
    out = {}
    for season, prefix in SEASONS.items():
        base, preds = season_preds(prefix)
        dates = base.index.get_level_values("target_date")
        decapr = dates.month.isin([12, 1, 2, 3, 4])
        hol = ((base["cn_long_block"] == 1) | (base["hk_holiday"] == 1)).values
        out[("Dec-Apr", season)] = mase(base, preds, decapr)
        out[("Dec-Apr ordinary", season)] = mase(base, preds, decapr & ~hol)
        out[("Dec-Apr holiday", season)] = mase(base, preds, decapr & hol)
        out[("all days", season)] = mase(base, preds, slice(None))
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    for subset in ["Dec-Apr", "Dec-Apr ordinary", "Dec-Apr holiday", "all days"]:
        t = df[subset].copy()
        t["mean"] = t.mean(axis=1)
        print(f"=== MASE (naive-7), {subset} ===")
        print(t.round(3).to_string())
        rel = (df[subset].div(df[subset].loc["Final: XGB+LGBM"]) - 1) * 100
        print(f"--- % vs final ---\n{rel.round(1).to_string()}\n")
    df.round(4).to_csv("reports/compare_catboost_summary.csv")


if __name__ == "__main__":
    main()
