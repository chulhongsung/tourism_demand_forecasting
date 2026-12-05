"""Chronos 70% intervals and point forecasts (scripts/validate_chronos.py) against the current final
interval / point pipeline, over three seasons.

Intervals (reports/compare_chronos_output.txt, _summary.csv), on the same rows as compare_ibug.py:
the same runs as scripts/compare_tft.py for each Chronos setting: raw, + CQR, + CQR widened to
contain the current point forecast, and the MQ + IBUG + Chronos average (raw quantiles averaged,
one CQR, contains point). 'Blended point + ...' is the candidate pipeline: point forecast = current
pipeline + Chronos median (50 / 50), interval = the three-way average after CQR, widened to contain
that blended point, scored with the blended point. The '<label>: raw' rows score the Chronos median (MASE7); the other rows
use the current pipeline's point forecast.

Point (reports/compare_chronos_point.csv, appended to the output), on all origins: MASE7 of the
current pipeline (XGB + LGBM, routed), the Chronos median, and their average (50 / 50, on the
count scale and on the log1p scale).

Run from the repository root (after the validate_chronos runs):  python -m scripts.compare_chronos
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_mqboost import SEASONS, load, masks, season_runs
from scripts.compare_tft import main
from tfc.metrics import add_scores, summarise

TAGS = {"chronos3": "Chronos-3", "chronos3_cov": "Chronos-3 + calendar",
        "chronos2": "Chronos-2", "chronos2_cov": "Chronos-2 + calendar"}
POINT_TAGS = ["chronos3_cov", "chronos3", "chronos2_cov"]


def point_table() -> pd.DataFrame:
    rows = []
    for name, prefix in SEASONS.items():
        _, point_all = season_runs(prefix)
        cur = point_all["Current pipeline (point)"]
        cands = {"Current pipeline": cur["xgb"]}
        for tag in POINT_TAGS:
            q = load(prefix + tag)["q50"].reindex(cur.index)
            cands[f"{TAGS[tag]} (median)"] = q
            cands[f"Current + {TAGS[tag]}, average"] = (cur["xgb"] + q) / 2
            cands[f"Current + {TAGS[tag]}, log average"] = np.expm1((np.log1p(cur["xgb"]) + np.log1p(q)) / 2)
        for run, pt in cands.items():
            p = cur.copy()
            p["q50"] = p["q15"] = p["q85"] = pt
            s = add_scores(p)
            for mname, m in masks(p).items():
                rows.append({"season": name, "subset": mname, "run": run, "MASE7": summarise(s[m])["MASE7"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(TAGS, "chronos", blend=True)
    pt = point_table()
    pt.to_csv("reports/compare_chronos_point.csv", index=False)
    lines = ["===== Point MASE7, all origins ====="]
    for subset in ["all days", "Dec-Apr", "Dec-Apr, ordinary", "Dec-Apr, holiday"]:
        t = pt[pt["subset"] == subset].pivot(index="run", columns="season", values="MASE7")[list(SEASONS)]
        t["mean"] = t.mean(axis=1)
        lines += [f"--- {subset} ---", t.reindex(pt["run"].unique()).round(3).to_string()]
    text = "\n".join(lines)
    with Path("reports/compare_chronos_output.txt").open("a") as f:
        f.write("\n" + text + "\n")
    print(text)
    sys.exit(0)
