"""Point and interval scores used in the validation reports.

Interval: the central 70% prediction interval [L, U] = [q15, q85] (alpha = 0.3).
- Winkler score: (U - L) + 2/alpha * (L - y) if y < L, + 2/alpha * (y - U) if y > U. Lower is better.
- Scaled Winkler (MSIS-style): the Winkler score averaged over the scored days of one (origin, series),
  divided by that series' in-sample 7-day naive MAE (the MASE denominator), then averaged over
  (origin, series). Comparable across series of very different size, like MASE.
- Coverage: share of actuals inside [L, U] (target 70%).
"""
import numpy as np
import pandas as pd

ALPHA = 0.3


def winkler(y, lo, hi, alpha: float = ALPHA):
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return (hi - lo) + 2 / alpha * np.clip(lo - y, 0, None) + 2 / alpha * np.clip(y - hi, 0, None)


def add_scores(p: pd.DataFrame, point="q50", lo="q15", hi="q85") -> pd.DataFrame:
    p = p.copy()
    p["ae"] = (p[point] - p["y"]).abs()
    p["winkler"] = winkler(p["y"], p[lo], p[hi])
    p["covered"] = ((p["y"] >= p[lo]) & (p["y"] <= p[hi])).astype(float)
    p["below"] = (p["y"] < p[lo]).astype(float)
    p["above"] = (p["y"] > p[hi]).astype(float)
    p["width"] = p[hi] - p[lo]
    return p


def summarise(p: pd.DataFrame) -> pd.Series:
    """p: rows already scored with add_scores (and restricted to the scored days)."""
    g = p.groupby(["origin", "series"])
    first = g[["scale1", "scale7"]].first()
    return pd.Series({
        "MASE7": (g["ae"].mean() / first["scale7"]).mean(),
        "MASE1": (g["ae"].mean() / first["scale1"]).mean(),
        "sWinkler7": (g["winkler"].mean() / first["scale7"]).mean(),
        "Winkler": p["winkler"].mean(),
        "coverage %": p["covered"].mean() * 100,
        "below %": p["below"].mean() * 100,
        "above %": p["above"].mean() * 100,
        "rel. width %": p["width"].sum() / p["y"].sum() * 100,
        "rows": float(len(p)),
    })


def interval_report(p: pd.DataFrame, point="q50", lo="q15", hi="q85") -> pd.Series:
    return summarise(add_scores(p, point, lo, hi))
