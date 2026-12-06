"""Seed variation of the fine-tuned Chronos-2 (validate_chronos --finetune-steps 1000 --finetune-mode full
--finetune-lr 1e-6, seeds 42 / 1 / 2) and of the pipeline that uses it, over three seasons, on the same
rows as scripts/compare_ibug.py.

Runs:
- MQ + IBUG (GBDT point): the final before Chronos
- final: GBDT + C3: point 1/2 GBDT + 1/2 Chronos-3; interval MQ + IBUG + Chronos-3, CQR, contains point
- C2 alone, <seed>: the fine-tuned Chronos-2's own median and raw [q15, q85]
- GBDT/2 + C3/4 + C2/4, <seed>: point 1/2 GBDT + 1/4 Chronos-3 + 1/4 Chronos-2; interval MQ + IBUG +
  Chronos-3 + Chronos-2 averaged, one CQR, contains that point (scripts/forecast.py)
"seeds 42+1+2 avg" averages the three seeds' quantiles. The repeat of seed 42 (tag
s2324_chronos2_ft_full6_rep) checks that a fine-tuning run is reproducible.

Run from the repository root (after the validate_chronos runs, tags [s2425_|s2324_]chronos2_ft_full6[_seed1|_seed2]):
    python -m scripts.compare_chronos_seeds
Writes reports/compare_chronos_seeds_output.txt and _summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_ibug import interval
from scripts.compare_mqboost import Q, SEASONS, average, conformalise, contain_point, load, masks, route, season_runs
from scripts.compare_tft import mean_of
from tfc.metrics import add_scores, summarise

SEEDS = {"seed 42": ["chronos2_ft_full6"], "seed 1": ["chronos2_ft_full6_seed1"],
         "seed 2": ["chronos2_ft_full6_seed2"],
         "seeds 42+1+2 avg": ["chronos2_ft_full6", "chronos2_ft_full6_seed1", "chronos2_ft_full6_seed2"]}
rows = []
for sname, prefix in SEASONS.items():
    runs, point_all = season_runs(prefix)
    idx = runs["Current pipeline (point) + empirical"].index
    cur = point_all["Current pipeline (point)"]
    get = lambda t: load(prefix + t)
    mq = route(get("mq_xgb_winpath_prevhp"), get("mq_xgb_canton_other_tuned"), Q)
    ib = average(*(route(interval(get(f"ibug_{m}"), 50, "normal"),
                         interval(get(f"ibug_{m}_canton_other"), 50, "normal"), Q) for m in ["xgb", "lgbm"]), Q)
    c3 = get("chronos3_cov")
    g, q3 = cur["xgb"], c3["q50"].reindex(cur.index)
    cands = {"MQ + IBUG (GBDT point)": (g, [mq, ib], None),
             "final: GBDT + C3": ((g + q3) / 2, [mq, ib, c3], None)}
    for lab, tags in SEEDS.items():
        c2 = mean_of([get(t) for t in tags], Q)
        q2 = c2["q50"].reindex(cur.index)
        cands[f"C2 alone, {lab}"] = (q2, None, c2)
        cands[f"GBDT/2 + C3/4 + C2/4, {lab}"] = (g / 2 + (q3 + q2) / 4, [mq, ib, c3, c2], None)
    base_ok = conformalise(mean_of([mq, ib], Q))["calibrated"].reindex(idx).fillna(False).values
    for run, (pt, parts, raw) in cands.items():
        if parts is None:
            p = raw.reindex(idx)
        else:
            cq = conformalise(mean_of(parts, Q))
            p = contain_point(cq.reindex(idx), cur.assign(xgb=pt))
        p = p.assign(q50=pt.reindex(idx))[base_ok]
        s = add_scores(p)
        for mname, m in masks(p).items():
            rows.append({"season": sname, "subset": mname, "run": run, **summarise(s[m]).to_dict()})
res = pd.DataFrame(rows)
res.to_csv("reports/compare_chronos_seeds_summary.csv", index=False)
lines = []
pd.set_option("display.width", 250)
S = list(SEASONS)
order = list(res["run"].unique())
for sub in ["Dec-Apr", "Dec-Apr, ordinary", "Dec-Apr, holiday", "all days"]:
    for col in ["MASE7", "sWinkler7", "coverage %"]:
        t = res[res.subset == sub].pivot(index="run", columns="season", values=col)[S]
        if col != "coverage %":
            t["mean"] = t.mean(axis=1)
        lines += [f"== {sub} / {col}", t.reindex(order).round(3).to_string()]
rep = pd.read_csv("reports/validation_predictions_s2324_chronos2_ft_full6_rep.csv")
orig = pd.read_csv("reports/validation_predictions_s2324_chronos2_ft_full6.csv")
diff = max(float(np.abs(rep[q] - orig[q]).max()) for q in ["q15", "q50", "q85"])
lines += ["", f"Repeat of seed 42 (2023-24): largest quantile difference {diff}"]
text = "\n".join(lines)
Path("reports/compare_chronos_seeds_output.txt").write_text(text + "\n")
print(text)
