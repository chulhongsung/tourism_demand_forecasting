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
Point: MASE7 of the TFT median (q50) in the '<TFT>: raw' rows; every other row is scored with the
current pipeline's point forecast (XGB + LGBM), so its MASE7 is the current pipeline's.
Two TFT settings (TAGS): targets before 2023-03-01 left out of the loss (--train-start 2023-03-01,
the post-reopening ramp) and all history.

Run from the repository root (after the validate_tft runs, tags [s2425_|s2324_]tft_ts and tft):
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

# validate_tft runs (season prefix + tag): targets from 2023-03 only (--train-start), all history
TAGS = {"tft_ts": "TFT (from 2023-03)", "tft": "TFT (all history)"}


def mean_of(parts, cols):
    p = parts[0].copy()
    p[cols] = sum(x[cols].reindex(p.index) for x in parts) / len(parts)
    return p


def season(prefix, tags=None, blend=False):
    tags = TAGS if tags is None else tags
    runs, point_all = season_runs(prefix)
    ref = runs["Current pipeline (point) + empirical"]
    idx = ref.index
    cur = point_all["Current pipeline (point)"]
    get = lambda tag: load(prefix + tag)
    mq_raw = route(get("mq_xgb_winpath_prevhp"), get("mq_xgb_canton_other_tuned"), Q)
    ib_raw = average(*(route(interval(get(f"ibug_{m}"), 50, "normal"),
                             interval(get(f"ibug_{m}_canton_other"), 50, "normal"), Q) for m in ["xgb", "lgbm"]), Q)
    both = conformalise(average(mq_raw, ib_raw, Q))
    out = {
        "Empirical interval": ref,
        "Final: MQ + IBUG k=50, CQR, contains point": contain_point(both.reindex(idx), cur),
    }
    ok = pd.Series(True, index=idx)
    for tag, label in tags.items():
        tft = get(tag)
        tft_cqr = conformalise(tft)
        three = conformalise(mean_of([mq_raw, ib_raw, tft], Q))
        out.update({
            f"{label}: raw": tft.reindex(idx),
            f"{label}: + CQR": tft_cqr.reindex(idx),
            f"{label}: + CQR, contains point": contain_point(tft_cqr.reindex(idx), cur),
            f"MQ + IBUG + {label}: CQR, contains point": contain_point(three.reindex(idx), cur),
        })
        if blend:  # point forecast = current pipeline + this model's median, 50 / 50
            bp = cur.assign(xgb=(cur["xgb"] + tft["q50"].reindex(cur.index)) / 2)
            out[f"Blended point + MQ + IBUG + {label}: CQR, contains blended point"] = \
                contain_point(three.reindex(idx), bp).assign(q50=bp["xgb"].reindex(idx))
        ok &= tft_cqr["calibrated"].reindex(idx).fillna(False)
    # the point forecast scored with each run: the current pipeline's, except for the raw TFT rows
    for k in out:
        if not k.endswith(": raw") and "blended point" not in k:
            out[k] = out[k].assign(q50=cur["xgb"].reindex(idx))
    ok = ok.values
    return {k: v[ok] for k, v in out.items()}, int((~ok).sum())


def main(tags=None, name="tft", blend=False):
    """Score the runs of `tags` (validation tag -> label) and write reports/compare_<name>_*."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    table, lines = [], []
    for season_name, prefix in SEASONS.items():
        runs, dropped = season(prefix, tags, blend)
        lines.append(f"{season_name}: rows without a calibration set dropped: {dropped}")
        for run, p in runs.items():
            s = add_scores(p)
            for mname, m in masks(p).items():
                table.append({"season": season_name, "subset": mname, "run": run, **summarise(s[m]).to_dict()})
    res = pd.DataFrame(table)
    res.to_csv(f"reports/compare_{name}_summary.csv", index=False)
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
    Path(f"reports/compare_{name}_output.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
