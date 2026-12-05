"""TFT 70% intervals (scripts/validate_tft.py) against the current final interval and the empirical
interval, over three seasons, on the same rows as scripts/compare_ibug.py.

Runs:
- Empirical interval: around the current point forecast (scripts/compare_mqboost.empirical)
- Final (MQ + IBUG k=50): the current forecast.py interval, raw MQ-XGB and IBUG intervals averaged,
  one CQR, widened to contain the current point forecast
- TFT raw: [q15, q85] straight from the TFT
- TFT + CQR: the same rolling CQR as for the other intervals
- TFT + CQR, contains point: widened to contain the current point forecast (as forecast.py does)
- MQ + IBUG + TFT: the three raw intervals averaged (equal weights, quantile by quantile), one CQR,
  contains point
Point: MASE of the TFT median (q50) and of the current pipeline (XGB + LGBM) on the same rows.

Run from the repository root (after the three validate_tft runs, tags tft, s2425_tft, s2324_tft):
    python -m scripts.compare_tft
Writes reports/compare_tft_output.txt and reports/compare_tft_summary.csv.
"""
import sys
from pathlib import Path

import pandas as pd

from scripts.compare_ibug import interval
from scripts.compare_mqboost import (Q, SEASONS, average, conformalise, contain_point, load, masks, route,
                                     season_runs)
from tfc.metrics import add_scores, summarise


def mean_of(parts, cols):
    p = parts[0].copy()
    p[cols] = sum(x[cols].reindex(p.index) for x in parts) / len(parts)
    return p


def season(prefix):
    runs, point_all = season_runs(prefix)
    ref = runs["Current pipeline (point) + empirical"]
    idx = ref.index
    cur = point_all["Current pipeline (point)"]
    get = lambda tag: load(prefix + tag)
    mq_raw = route(get("mq_xgb_winpath_prevhp"), get("mq_xgb_canton_other_tuned"), Q)
    ib_raw = average(*(route(interval(get(f"ibug_{m}"), 50, "normal"),
                             interval(get(f"ibug_{m}_canton_other"), 50, "normal"), Q) for m in ["xgb", "lgbm"]), Q)
    tft = get("tft")
    tft_cqr = conformalise(tft)
    both = conformalise(average(mq_raw, ib_raw, Q))
    three = conformalise(mean_of([mq_raw, ib_raw, tft], Q))
    out = {
        "Empirical interval": ref,
        "Final: MQ + IBUG k=50, CQR, contains point": contain_point(both.reindex(idx), cur),
        "TFT raw": tft.reindex(idx),
        "TFT + CQR": tft_cqr.reindex(idx),
        "TFT + CQR, contains point": contain_point(tft_cqr.reindex(idx), cur),
        "MQ + IBUG + TFT, CQR, contains point": contain_point(three.reindex(idx), cur),
    }
    # the point forecast scored with each run: current pipeline for the runs widened to contain it
    for k in out:
        if "contains point" in k or k == "Empirical interval":
            out[k] = out[k].assign(q50=cur["xgb"].reindex(idx))
    ok = tft_cqr["calibrated"].reindex(idx).fillna(False).values
    return {k: v[ok] for k, v in out.items()}, int((~ok).sum())


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    table, lines = [], []
    for name, prefix in SEASONS.items():
        runs, dropped = season(prefix)
        lines.append(f"{name}: rows without a TFT calibration set dropped: {dropped}")
        for run, p in runs.items():
            s = add_scores(p)
            for mname, m in masks(p).items():
                table.append({"season": name, "subset": mname, "run": run, **summarise(s[m]).to_dict()})
    res = pd.DataFrame(table)
    res.to_csv("reports/compare_tft_summary.csv", index=False)
    order = list(runs)
    lines.append("")
    for subset in ["Dec-Apr", "Dec-Apr, ordinary", "Dec-Apr, holiday", "all days"]:
        lines.append(f"===== {subset} =====")
        for col in ["MASE7", "sWinkler7", "coverage %", "below %", "above %", "rel. width %"]:
            t = res[res["subset"] == subset].pivot(index="run", columns="season", values=col)[list(SEASONS)]
            if col in ("MASE7", "sWinkler7"):
                t["mean"] = t.mean(axis=1)
            lines.append(f"--- {col} ---")
            lines.append(t.reindex(order).round(3).to_string())
        lines.append("")
    text = "\n".join(lines)
    Path("reports/compare_tft_output.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
