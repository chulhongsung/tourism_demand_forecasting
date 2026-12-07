"""Score the final models on each competition round's forecast period, from the saved validation predictions.

A round forecasts the target dates [start, end] (ROUNDS, month-day of the 2026-27 season). Each validation
season is scored on the same month-days of its own year. Rounds near the Lunar New Year (CNY_ALIGNED) are
also scored on the period at the same distance from that season's Lunar New Year ("<round>, CNY-aligned"),
since the holiday moves by up to three weeks between years. Two ways each:
- period: every validation row (any origin, days 2-15) whose target date is in the period
- round origin: the validation origin closest to the round's origin (start - 1 day), its days 2-15 that
  fall in the period (validation origins are Saturdays, so a few days of the period can be missing)

Runs (scripts/forecast.py, without changes):
- Final: point 1/2 GBDT + 1/4 Chronos-3 + 1/4 fine-tuned Chronos-2; interval MQ-XGB + IBUG + Chronos-3 +
  Chronos-2 averaged, one CQR, widened to contain the point
- GBDT: point XGB + LGBM average (Canton-routed); interval MQ-XGB + IBUG, CQR, contains point
- Chronos-3 alone, Chronos-2 alone (fine-tuned): own median and raw [q15, q85]
- Same weekday, median of 4 weeks: point only

Point scores use every row. The CQR is fitted as in forecast.py: earlier validation rows of the same
horizon from the last 52 weeks (--cal-weeks), across seasons (2024-25 is calibrated partly on 2023-24, and
2025-26 on 2024-25), so the interval is scored on the rows that have 60+ calibration rows per horizon
(all of 2025-26 and 2024-25 in December; part of 2023-24, which has no earlier season).

Run from the repository root:
    python -m scripts.evaluate_rounds
Writes reports/evaluate_rounds_output.txt and reports/evaluate_rounds_summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_ibug import interval
from scripts.compare_mqboost import Q, average, conformalise, contain_point, load, route, season_runs
from scripts.compare_tft import mean_of
from tfc.calendar import CNY_DATES
from tfc.metrics import add_scores, summarise

# round -> (first, last target date) as month-day; None until the round's period is known
ROUNDS = {
    "Round 1": ("12-14", "12-28"),
    "Round 2": ("01-12", "01-26"),
    "Round 3": ("02-17", "03-03"),
    "Round 4": ("03-18", "04-01"),
    "Round 5": ("04-16", "04-30"),
}
CNY_ALIGNED = ["Round 2", "Round 3"]
CNY_2027 = pd.Timestamp("2027-02-06")
SEASONS = [("2025-26", ""), ("2024-25", "s2425_"), ("2023-24", "s2324_")]  # newest first, for the tables
CAL_WEEKS = 52
RUNS = ["Final", "GBDT", "Chronos-3 alone", "Chronos-2 alone (fine-tuned)", "Same weekday, median of 4 weeks"]


def season_dates(season: str, md: str) -> pd.Timestamp:
    """Month-day of the season starting in November of season[:4] (Nov-Dec: that year, else the next)."""
    y0 = int(season[:4])
    month = int(md[:2])
    return pd.Timestamp(f"{y0 if month >= 11 else y0 + 1}-{md}")


def periods(rname, period, season):
    """[(label, start, end)] of a round in one validation season: same month-days, and for CNY_ALIGNED
    rounds also shifted by the gap between that season's Lunar New Year and 2027's."""
    out = [(rname, season_dates(season, period[0]), season_dates(season, period[1]))]
    if rname in CNY_ALIGNED:
        cny = CNY_DATES[CNY_DATES.year == int(season[:4]) + 1][0]
        shift = cny - CNY_2027
        s27, e27 = season_dates("2026-27", period[0]), season_dates("2026-27", period[1])
        out.append((f"{rname}, CNY-aligned", s27 + shift, e27 + shift))
    return out


def build():
    """Point forecasts and intervals of every run on all validation rows of the three seasons."""
    parts, curs, season_of = {k: [] for k in ["mq", "ib", "c3", "c2"]}, [], []
    for sname, prefix in SEASONS:
        _, point_all = season_runs(prefix)
        cur = point_all["Current pipeline (point)"]
        get = lambda tag: load(prefix + tag)
        parts["mq"].append(route(get("mq_xgb_winpath_prevhp"), get("mq_xgb_canton_other_tuned"), Q))
        parts["ib"].append(average(*(route(interval(get(f"ibug_{m}"), 50, "normal"),
                                           interval(get(f"ibug_{m}_canton_other"), 50, "normal"), Q)
                                     for m in ["xgb", "lgbm"]), Q))
        parts["c3"].append(get("chronos3_cov"))
        parts["c2"].append(get("chronos2_ft_full6"))
        curs.append(cur)
        season_of.append(pd.Series(sname, index=cur.index))
    C = {k: pd.concat(v).sort_index() for k, v in parts.items()}
    cur = pd.concat(curs).sort_index()
    season = pd.concat(season_of).sort_index()
    g = cur["xgb"]
    q3, q2 = C["c3"]["q50"].reindex(cur.index), C["c2"]["q50"].reindex(cur.index)
    final_iv = conformalise(mean_of([C["mq"], C["ib"], C["c3"], C["c2"]], Q), CAL_WEEKS)
    gbdt_iv = conformalise(mean_of([C["mq"], C["ib"]], Q), CAL_WEEKS)
    runs = {
        "Final": (g / 2 + (q3 + q2) / 4, final_iv),
        "GBDT": (g, gbdt_iv),
        "Chronos-3 alone": (q3, C["c3"].assign(calibrated=True)),
        "Chronos-2 alone (fine-tuned)": (q2, C["c2"].assign(calibrated=True)),
        "Same weekday, median of 4 weeks": (cur["median4"], None),
    }
    out = {}
    for run, (pt, iv) in runs.items():
        p = cur[["h", "y", "scale1", "scale7"]].copy()
        if iv is None:
            p["q15"], p["q85"], p["calibrated"] = np.nan, np.nan, False
        else:
            iv = iv.reindex(cur.index)
            if run in ("Final", "GBDT"):
                iv = contain_point(iv, cur.assign(xgb=pt))
            p["q15"], p["q85"], p["calibrated"] = iv["q15"], iv["q85"], iv["calibrated"].fillna(False).astype(bool)
        p["q50"] = pt
        out[run] = add_scores(p)
    return out, season


def main():
    scored, season = build()
    origins_all = scored["Final"].index.get_level_values("origin")
    dates_all = scored["Final"].index.get_level_values("target_date")
    rows = []
    views = [(label, sname, start, end) for rname, period in ROUNDS.items() if period is not None
             for sname, _ in SEASONS for label, start, end in periods(rname, period, sname)]
    for label, sname, start, end in views:
        ins = (season == sname).values
        avail = pd.DatetimeIndex(sorted(set(origins_all[ins])))
        ro = avail[np.abs((avail - (start - pd.Timedelta(days=1))).days).argmin()]
        subsets = {"period": ins & (dates_all >= start) & (dates_all <= end),
                   "round origin": ins & (origins_all == ro) & (dates_all >= start) & (dates_all <= end)}
        for sub, m in subsets.items():
            m = np.asarray(m)
            for run, s in scored.items():
                cal = s["calibrated"].values
                pt, iv = summarise(s[m]), summarise(s[m & cal]) if (m & cal).any() else None
                rows.append({"round": label, "season": sname, "subset": sub,
                             "period": f"{start.date()} .. {end.date()}",
                             "origin": str(ro.date()) if sub == "round origin" else "",
                             "run": run, "MASE7": pt["MASE7"], "rows": int(m.sum()),
                             "sWinkler7": iv["sWinkler7"] if iv is not None else np.nan,
                             "coverage %": iv["coverage %"] if iv is not None else np.nan,
                             "interval rows": int((m & cal).sum())})
    res = pd.DataFrame(rows)
    res.to_csv("reports/evaluate_rounds_summary.csv", index=False)
    pd.set_option("display.width", 250)
    S = [s for s, _ in SEASONS]
    lines = []
    for rname in res["round"].unique():
        r = res[res["round"] == rname]
        for sub in ["period", "round origin"]:
            rs = r[(r.subset == sub) & (r.run == "Final")].set_index("season").reindex(S)
            lines.append(f"===== {rname}, {sub} =====")
            lines.append("periods: " + ", ".join(f"{s} {p}" for s, p in rs["period"].items()))
            if sub == "round origin":
                lines.append("origins: " + ", ".join(rs["origin"]))
            lines.append(f"rows (point): {rs['rows'].tolist()}, rows (interval): {rs['interval rows'].tolist()}")
            for col in ["MASE7", "sWinkler7", "coverage %"]:
                t = r[r.subset == sub].pivot(index="run", columns="season", values=col)[S].reindex(RUNS)
                if col != "coverage %":
                    t["mean"] = t.mean(axis=1)
                lines += [f"--- {col} ---", t.round(3).to_string()]
            lines.append("")
    text = "\n".join(lines)
    Path("reports/evaluate_rounds_output.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
