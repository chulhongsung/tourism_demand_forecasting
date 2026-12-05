"""IBUG 70% intervals around the XGBoost / LightGBM point forecasts, over three seasons, compared with
the current interval (MQ-XGB + CQR) and the empirical interval (scripts/compare_mqboost.py).

IBUG (tfc.ibug, validate_xgb --ibug): for each test row, the k training rows that share the most
leaves with it, and the spread of their training targets (log residual vs. the same-weekday
baseline). Two ways to turn the spread into [q15, q85] around the model's point forecast c (log1p):
- 'normal'    (the paper's default): c -/+ z * sd, z = the 85% standard normal quantile
- 'empirical': c + (neighbour q15 - neighbour q50), c + (neighbour q85 - neighbour q50)
Per model the Canton model's rows are used on the two routed series (as for the point forecast);
'avg' averages the XGBoost and LightGBM quantiles (its q50 is the current point forecast).
'+ CQR' is the same rolling conformal calibration as for MQBoost; 'contains point' widens the
interval to the current point forecast where needed, as scripts/forecast.py does.
'MQ + IBUG': the current MQ-XGB interval and the IBUG XGB+LGBM average (normal) interval, quantiles
averaged, either after calibrating each with CQR or before one CQR of the average.

Scored on the same rows as compare_mqboost (origins with a calibration set).
Run from the repository root (after the validate_xgb --ibug runs):  python -m scripts.compare_ibug
Writes reports/compare_ibug_output.txt and reports/compare_ibug_summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from scripts.compare_mqboost import (ALPHA, Q, SEASONS, average, conformalise, contain_point, load, masks,
                                     route, season_runs)
from tfc.metrics import add_scores, summarise

KS = [50, 200, 1000]
Z = norm.ppf(1 - ALPHA / 2)


def interval(p: pd.DataFrame, k: int, method: str) -> pd.DataFrame:
    p = p.copy()
    c = p["log_center"]
    if method == "normal":
        lo, hi = c - Z * p[f"ibug{k}_sd"], c + Z * p[f"ibug{k}_sd"]
    else:
        lo = c + p[f"ibug{k}_q15"] - p[f"ibug{k}_q50"]
        hi = c + p[f"ibug{k}_q85"] - p[f"ibug{k}_q50"]
    p["q15"], p["q85"] = np.expm1(lo).clip(lower=0), np.expm1(hi)
    return p


def season(prefix):
    runs, point_all = season_runs(prefix)
    ref = runs["Current pipeline (point) + empirical"]
    idx = ref.index
    cur = point_all["Current pipeline (point)"]
    get = lambda tag: load(prefix + tag)
    out = {"Empirical interval": ref,
           "MQ-XGB + CQR [tuned, win+path], contains point (current)":
               runs["MQ-XGB routed + CQR [tuned, win+path], contains point"]}
    # the IBUG runs refit the same models: their point forecasts must match the saved ones
    check = {}
    for m, plain_ref, canton_ref in [("xgb", "tuned_winpath", "canton_other_tuned"),
                                     ("lgbm", "lgbm_tuned_winpath", "lgbm_canton_other_tuned")]:
        for tag, ref_tag in [(f"ibug_{m}", plain_ref), (f"ibug_{m}_canton_other", canton_ref)]:
            a, b = get(tag), get(ref_tag)
            check[tag] = float((a["xgb"] - b["xgb"].reindex(a.index)).abs().max())
    base = {m: (get(f"ibug_{m}"), get(f"ibug_{m}_canton_other")) for m in ["xgb", "lgbm"]}
    for k in KS:
        for method in ["normal", "empirical"]:
            per = {m: route(interval(b[0], k, method), interval(b[1], k, method), Q) for m, b in base.items()}
            per["avg"] = average(per["xgb"], per["lgbm"], Q)
            for m, p in per.items():
                label = f"IBUG {m.upper() if m != 'avg' else 'XGB+LGBM avg'}, k={k}, {method}"
                out[f"{label}, raw"] = p.reindex(idx)
                cq = conformalise(p).reindex(idx)
                out[f"{label} + CQR"] = cq
                if m == "avg":
                    out[f"{label} + CQR, contains point"] = contain_point(cq, cur)
    # IBUG (avg, normal) combined with the current MQ-XGB interval, quantiles averaged:
    # (a) average the two CQR-calibrated intervals; (b) average the raw intervals, then CQR
    mq_raw = route(get("mq_xgb_winpath_prevhp"), get("mq_xgb_canton_other_tuned"), Q)
    mq_cqr = conformalise(mq_raw)
    for k in KS:
        ib_raw = average(*(route(interval(base[m][0], k, "normal"), interval(base[m][1], k, "normal"), Q)
                           for m in ["xgb", "lgbm"]), Q)
        ib_cqr = conformalise(ib_raw)
        a = average(mq_cqr, ib_cqr, Q).reindex(idx)
        a["calibrated"] = mq_cqr["calibrated"].reindex(idx) & ib_cqr["calibrated"].reindex(idx)
        out[f"MQ + IBUG avg k={k}: average of the CQR intervals, contains point"] = contain_point(a, cur)
        b = conformalise(average(mq_raw, ib_raw, Q)).reindex(idx)
        out[f"MQ + IBUG avg k={k}: CQR of the averaged raw intervals, contains point"] = contain_point(b, cur)
    return out, check


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    table, lines = [], []
    for name, prefix in SEASONS.items():
        runs, check = season(prefix)
        lines.append(f"{name}: max |point forecast - saved validation| per IBUG run: "
                     + ", ".join(f"{t} {v:.3g}" for t, v in check.items()))
        for run, p in runs.items():
            s = add_scores(p)
            for mname, m in masks(p).items():
                table.append({"season": name, "subset": mname, "run": run, **summarise(s[m]).to_dict()})
    res = pd.DataFrame(table)
    res.to_csv("reports/compare_ibug_summary.csv", index=False)
    lines.append("")
    for subset in ["Dec-Apr", "Dec-Apr, holiday", "all days"]:
        lines.append(f"===== {subset} =====")
        for col in ["sWinkler7", "coverage %", "rel. width %"]:
            t = res[res["subset"] == subset].pivot(index="run", columns="season", values=col)[list(SEASONS)]
            if col == "sWinkler7":
                t["mean"] = t.mean(axis=1)
            lines.append(f"--- {col} ---")
            lines.append(t.sort_index().round(3).to_string())
        lines.append("")
    text = "\n".join(lines)
    Path("reports/compare_ibug_output.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
