"""Summarise XGBoost / LightGBM validation runs over the three competition-like seasons.

Seasons (prefix of the run tag): '' = 2025-26 (52 origins), 's2425_' = 2024-25 and 's2324_' =
2023-24 (23 origins each). For each run it reports MASE (7-day naive scale) over all scored days,
over target days in December-April, and over the Canton Fair window for the 'Other' series.
'route:<base>+<canton>' rows use the <base> run everywhere except XRL / Shenzhen Bay 'Other'
during the Canton Fair window, where they use the <canton> run (the routing recommended in README).
'ens:<run>|<run>' rows are the equal-weight average of two runs (each may itself be a route: run).

Run from the repository root:  python -m scripts.compare_seasons RUN [RUN ...]
RUN is a tag without the season prefix ('base' for the default run), route:BASE+CANTON or ens:RUN|RUN.
"""
import sys

import pandas as pd

from tfc.calendar import canton_calendar

SEASONS = {"2025-26": "", "2024-25": "s2425_", "2023-24": "s2324_"}
ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]


def tag_for(prefix, run):
    if run == "base":
        return prefix.rstrip("_")
    return prefix + run


def load(tag):
    suffix = f"_{tag}" if tag else ""
    p = pd.read_csv(f"reports/validation_predictions{suffix}.csv", parse_dates=["origin", "target_date"])
    p = p[p["h"].between(2, 15) & p["y"].notna()]
    return p.set_index(["origin", "target_date", "series"]).sort_index()


def mase(p, mask):
    q = p[mask].assign(ae=lambda d: (d["xgb"] - d["y"]).abs()).reset_index()
    g = q.groupby(["origin", "series"])
    return (g["ae"].mean() / g["scale7"].first()).mean()


def main():
    runs = sys.argv[1:]
    rows = []
    for season, prefix in SEASONS.items():
        cache = {}

        def get(run):
            if run not in cache:
                cache[run] = load(tag_for(prefix, run))
            return cache[run]

        def resolve(run):
            if run.startswith("ens:"):
                a, b = (resolve(r) for r in run[4:].split("|"))
                p = a.copy()
                p["xgb"] = (a["xgb"] + b["xgb"].reindex(a.index)) / 2
                return p
            if run.startswith("route:"):
                base_run, canton_run = run[6:].split("+")
                p = get(base_run).copy()
                c = get(canton_run).reindex(p.index)
                dates = p.index.get_level_values("target_date")
                cf = canton_calendar(dates.min(), dates.max())
                win = dates.map(cf["cf_session_day"].notna()).values.astype(bool)
                sel = win & p.index.get_level_values("series").isin(ROUTED)
                p.loc[sel, "xgb"] = c.loc[sel, "xgb"].values
                return p
            return get(run)

        for run in runs:
            p = resolve(run)
            dates = p.index.get_level_values("target_date")
            cf = canton_calendar(dates.min(), dates.max())
            win = dates.map(cf["cf_session_day"].notna()).values.astype(bool)
            other = p.index.get_level_values("series").str.endswith("Other")
            season_mask = dates.month.isin([12, 1, 2, 3, 4])
            rows.append({"season": season, "run": run, "all days": mase(p, slice(None)),
                         "Dec-Apr": mase(p, season_mask),
                         "Canton window, Other": mase(p, win & other)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for col in ["all days", "Dec-Apr", "Canton window, Other"]:
        print(f"=== MASE, {col} ===")
        print(out.pivot(index="run", columns="season", values=col).reindex(runs)[list(SEASONS)].round(3).to_string())
        print()


if __name__ == "__main__":
    main()
