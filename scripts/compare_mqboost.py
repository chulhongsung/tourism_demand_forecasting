"""Compare MQBoost point and 70% interval forecasts with the current pipeline, over three seasons.

Point forecasts (MASE, 7-day naive scale):
- current pipeline: XGBoost + LightGBM average, both routed (README, "최종 권장 파이프라인"), with the
  Optuna-tuned hyperparameters and the ordered calendar features on the plain models
  (validation tags tuned_winpath / canton_other_tuned); the untuned pipeline is kept for reference
- MQBoost median (q50) from the XGBoost / LightGBM backends, routed the same way, and their average

Interval forecasts, central 70% interval (alpha = 0.3; tfc.metrics):
- 'MQ raw':   [q15, q85] straight from MQBoost
- 'MQ + CQR': the same interval after rolling conformalised quantile regression. At origin T the
  lower and upper ends are shifted on the log scale by the empirical 85% quantile of
  log1p(q15) - log1p(y) and log1p(y) - log1p(q85) over earlier scored rows of the same horizon
  whose target day is <= T (so known at T). No shift while fewer than MIN_CAL rows exist.
- '..., contains point': the CQR interval widened where needed to contain the current pipeline's
  point forecast, as in scripts/forecast.py. '[tuned, win+path]' is the forecast.py setting: MQ-XGB
  with the earlier tuned hyperparameters and the ordered calendar features on the plain model.
- 'Point + empirical': reference interval around the current pipeline's point forecast, from the
  15% / 85% quantiles of past log errors log1p(y) - log1p(point), same horizon, same rolling rule.

Quantile averaging: the XGB + LGBM average of q15 / q50 / q85 is the average of the two
quantile functions (Vincentization), which keeps the levels.

Run from the repository root (after the validate_mqboost runs):  python -m scripts.compare_mqboost
Writes reports/compare_mqboost_output.txt and reports/compare_mqboost_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tfc.calendar import canton_calendar
from tfc.metrics import ALPHA, add_scores, summarise

SEASONS = {"2025-26": "", "2024-25": "s2425_", "2023-24": "s2324_"}
ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
KEY = ["origin", "target_date", "series"]
Q = ["q15", "q50", "q85"]
MIN_CAL = 60  # calibration rows per horizon (3 origins x 20 series) before the conformal shift starts


def load(tag):
    p = pd.read_csv(f"reports/validation_predictions{'_' + tag if tag else ''}.csv",
                    parse_dates=["origin", "target_date"])
    p = p[p["h"].between(2, 15) & p["y"].notna()]
    if "q50" not in p:
        p["q50"] = p["xgb"]
    return p.set_index(KEY).sort_index()


def canton_window(index) -> np.ndarray:
    dates = index.get_level_values("target_date")
    cf = canton_calendar(dates.min(), dates.max())
    return dates.map(cf["cf_session_day"].notna()).values.astype(bool)


def route(base, canton, cols):
    p = base.copy()
    c = canton.reindex(p.index)
    sel = canton_window(p.index) & p.index.get_level_values("series").isin(ROUTED)
    p.loc[sel, cols] = c.loc[sel, cols].values
    return p


def average(a, b, cols):
    p = a.copy()
    p[cols] = (a[cols] + b[cols].reindex(a.index)) / 2
    return p


def rolling_shift(p: pd.DataFrame, lo_score: pd.Series, hi_score: pd.Series, level: float, weeks=None):
    """Per row, the empirical `level` quantile of lo_score and hi_score over earlier rows of the same
    horizon whose target day is <= the row's origin (and, with `weeks`, within that many weeks before
    it, as forecast.py --cal-weeks). NaN when fewer than MIN_CAL rows."""
    df = pd.DataFrame({"lo": lo_score.values, "hi": hi_score.values,
                       "h": p["h"].values,
                       "origin": p.index.get_level_values("origin"),
                       "target_date": p.index.get_level_values("target_date")})
    out_lo = np.full(len(df), np.nan)
    out_hi = np.full(len(df), np.nan)
    for (h, origin), idx in df.groupby(["h", "origin"]).groups.items():
        cal = df[(df["h"] == h) & (df["target_date"] <= origin)]
        if weeks is not None:
            cal = cal[cal["target_date"] > origin - pd.Timedelta(weeks=weeks)]
        n = len(cal)
        if n < MIN_CAL:
            continue
        lvl = min(1.0, np.ceil((n + 1) * level) / n)  # finite-sample conformal level
        out_lo[df.index.get_indexer(idx)] = np.quantile(cal["lo"], lvl)
        out_hi[df.index.get_indexer(idx)] = np.quantile(cal["hi"], lvl)
    return out_lo, out_hi


def conformalise(p: pd.DataFrame, weeks=None) -> pd.DataFrame:
    """CQR on the log scale, separately for each end (each tail keeps alpha / 2)."""
    ly, llo, lhi = np.log1p(p["y"]), np.log1p(p["q15"]), np.log1p(p["q85"])
    s_lo, s_hi = rolling_shift(p, llo - ly, ly - lhi, 1 - ALPHA / 2, weeks)
    p = p.copy()
    p["q15"] = np.expm1(llo - np.nan_to_num(s_lo)).clip(lower=0)
    p["q85"] = np.expm1(lhi + np.nan_to_num(s_hi))
    p["calibrated"] = ~np.isnan(s_lo)
    return p


def empirical(p: pd.DataFrame) -> pd.DataFrame:
    """Interval around q50 from past log errors of the same horizon."""
    err = np.log1p(p["y"]) - np.log1p(p["q50"])
    # 15% quantile of err = -(85% quantile of -err)
    s_lo, s_hi = rolling_shift(p, -err, err, 1 - ALPHA / 2)
    p = p.copy()
    lq = np.log1p(p["q50"])
    p["q15"] = np.expm1(lq - s_lo).clip(lower=0)
    p["q85"] = np.expm1(lq + s_hi)
    p["calibrated"] = ~np.isnan(s_lo)
    return p


def contain_point(p: pd.DataFrame, point: pd.DataFrame) -> pd.DataFrame:
    """Widen [q15, q85] where needed so it contains the point forecast (point['xgb'])."""
    p = p.copy()
    pt = point["xgb"].reindex(p.index)
    p["q15"], p["q85"] = np.minimum(p["q15"], pt), np.maximum(p["q85"], pt)
    return p


def season_runs(prefix):
    get = lambda tag: load(prefix + tag if tag else prefix.rstrip("_"))
    # current pipeline: tuned hyperparameters, ordered calendar features on the plain models
    cur_x = route(get("tuned_winpath"), get("canton_other_tuned"), ["xgb", "q50"])
    cur_l = route(get("lgbm_tuned_winpath"), get("lgbm_canton_other_tuned"), ["xgb", "q50"])
    cur = average(cur_x, cur_l, ["xgb", "q50"])
    # the pipeline before tuning, for reference (the earlier README tables compared against it)
    old = average(route(get(""), get("canton_other"), ["xgb", "q50"]),
                  route(get("lgbm"), get("lgbm_canton_other"), ["xgb", "q50"]), ["xgb", "q50"])
    idx = None
    runs, point_all = {}, {"Current pipeline (point)": cur}
    for v, label in [("", ""), ("_tuned", " [tuned]")]:
        if v and not Path(f"reports/validation_predictions_{prefix}mq_xgb{v}.csv").exists():
            continue
        mq_x = route(get(f"mq_xgb{v}"), get(f"mq_xgb_canton_other{v}"), Q)
        mq_l = route(get(f"mq_lgbm{v}"), get(f"mq_lgbm_canton_other{v}"), Q)
        mq = average(mq_x, mq_l, Q)
        idx = mq.index if idx is None else idx
        mq_x, mq_l, mq = mq_x.reindex(idx), mq_l.reindex(idx), mq.reindex(idx)
        runs.update({
            f"MQ-XGB routed, raw{label}": mq_x,
            f"MQ-LGBM routed, raw{label}": mq_l,
            f"MQ avg routed, raw{label}": mq,
            f"MQ-XGB routed + CQR{label}": conformalise(mq_x),
            f"MQ avg routed + CQR{label}": conformalise(mq),
        })
        if not v:
            runs["MQ avg (no routing), raw"] = average(get("mq_xgb"), get("mq_lgbm"), Q).reindex(idx)
        point_all.update({f"MQ avg routed (q50){label}": mq, f"MQ-XGB routed (q50){label}": mq_x,
                          f"MQ-LGBM routed (q50){label}": mq_l})
    # MQ-XGB with the ordered calendar features on the plain model (validate_mqboost --cal-window 3
    # --cal-path): earlier tuned hyperparameters ('tuned') or re-tuned with the features ('retuned')
    for v, label in [("_winpath_prevhp", " [tuned, win+path]"), ("_winpath_tuned", " [retuned, win+path]")]:
        if not Path(f"reports/validation_predictions_{prefix}mq_xgb{v}.csv").exists():
            continue
        mq_x = route(get(f"mq_xgb{v}"), get("mq_xgb_canton_other_tuned"), Q)
        runs[f"MQ-XGB routed, raw{label}"] = mq_x.reindex(idx)
        runs[f"MQ-XGB routed + CQR{label}"] = conformalise(mq_x).reindex(idx)
        point_all[f"MQ-XGB routed (q50){label}"] = mq_x
    # forecast.py: the interval is widened where needed to contain the point forecast
    for label in [" [tuned]", " [tuned, win+path]"]:
        if f"MQ-XGB routed + CQR{label}" in runs:
            runs[f"MQ-XGB routed + CQR{label}, contains point"] = contain_point(
                runs[f"MQ-XGB routed + CQR{label}"], cur)
    point_all["Current pipeline (point)"] = cur.reindex(idx)
    point_all["Previous pipeline, untuned (point)"] = old.reindex(idx)
    runs = {"Current pipeline (point) + empirical": empirical(cur.reindex(idx)), **runs}
    # Score every run on the same rows: origins where the rolling calibration sets exist.
    common = runs["Current pipeline (point) + empirical"]["calibrated"]
    common &= runs["MQ avg routed + CQR"]["calibrated"]
    return {k: v[common.values] for k, v in runs.items()}, point_all


def masks(p):
    dates = p.index.get_level_values("target_date")
    hol = (p["cn_long_block"] == 1) | (p["hk_holiday"] == 1)
    return {"all days": np.ones(len(p), bool), "Dec-Apr": dates.month.isin([12, 1, 2, 3, 4]),
            "Dec-Apr, ordinary": dates.month.isin([12, 1, 2, 3, 4]) & ~hol.values,
            "Dec-Apr, holiday": dates.month.isin([12, 1, 2, 3, 4]) & hol.values}


def main():
    pd.set_option("display.width", 220)
    lines, table = [], []
    calibrated_from = {}
    detail = {}
    point_rows = []
    for season, prefix in SEASONS.items():
        runs, point_all = season_runs(prefix)
        for name, p in point_all.items():
            for mname in ["all days", "Dec-Apr"]:
                s = p.assign(ae=(p["q50"] - p["y"]).abs())
                m = masks(p)[mname]
                g = s[m].groupby(["origin", "series"])
                point_rows.append({"season": season, "subset": mname, "run": name,
                                   "MASE7": (g["ae"].mean() / g["scale7"].first()).mean()})
        for name, p in runs.items():
            s = add_scores(p)
            if "calibrated" in p:
                calibrated_from[(season, name)] = p.index.get_level_values("origin")[p["calibrated"].values].min()
            for mname, m in masks(p).items():
                table.append({"season": season, "subset": mname, "run": name, **summarise(s[m]).to_dict()})
            if season == "2025-26":
                detail[name] = s
    res = pd.DataFrame(table)
    res.to_csv("reports/compare_mqboost_summary.csv", index=False)

    pt = pd.DataFrame(point_rows)
    pt.to_csv("reports/compare_mqboost_point_all_origins.csv", index=False)
    for subset in ["all days", "Dec-Apr"]:
        lines.append(f"===== Point MASE7, all origins, {subset} =====")
        lines.append(pt[pt["subset"] == subset].pivot(index="run", columns="season", values="MASE7")
                     [list(SEASONS)].round(3).to_string())
    lines.append("")
    lines.append("Interval tables below: only origins where the rolling calibration sets exist.\n")
    for subset in ["all days", "Dec-Apr", "Dec-Apr, ordinary", "Dec-Apr, holiday"]:
        lines.append(f"===== {subset} =====")
        for col in ["MASE7", "sWinkler7", "coverage %", "below %", "above %", "rel. width %"]:
            t = res[res["subset"] == subset].pivot(index="run", columns="season", values=col)
            lines.append(f"--- {col} ---")
            lines.append(t.reindex(list(runs))[list(SEASONS)].round(3).to_string())
        lines.append("")

    # Dec-Apr of 2025-26 by horizon and by series for the main MQ run
    main_runs = [r for r in ["Current pipeline (point) + empirical", "MQ avg routed, raw", "MQ avg routed + CQR",
                             "MQ avg routed, raw [tuned]", "MQ avg routed + CQR [tuned]"] if r in detail]
    by_h, by_s = {}, {}
    for name in main_runs:
        s = detail[name]
        s = s[s.index.get_level_values("target_date").month.isin([12, 1, 2, 3, 4])]
        by_h[name] = s.groupby("h").apply(lambda d: summarise(d)[["MASE7", "sWinkler7", "coverage %"]])
        by_s[name] = s.groupby(level="series").apply(lambda d: summarise(d)[["MASE7", "sWinkler7", "coverage %"]])
    bh = pd.concat(by_h, axis=1)
    bs = pd.concat(by_s, axis=1)
    bh.round(3).to_csv("reports/compare_mqboost_by_horizon_2025-26_decapr.csv")
    bs.round(3).to_csv("reports/compare_mqboost_by_series_2025-26_decapr.csv")
    lines.append("===== 2025-26, Dec-Apr, by horizon =====")
    lines.append(bh.round(3).to_string())
    lines.append("\n===== 2025-26, Dec-Apr, by series =====")
    lines.append(bs.round(3).to_string())
    lines.append("\n===== First origin with a conformal / empirical calibration set =====")
    for (season, name), o in calibrated_from.items():
        lines.append(f"{season:8s} {name:40s} {o.date() if pd.notna(o) else '-'}")
    text = "\n".join(lines)
    Path("reports/compare_mqboost_output.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
