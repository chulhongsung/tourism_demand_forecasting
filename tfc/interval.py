"""Conformal calibration (CQR) of the 70% interval, as validated in scripts/compare_mqboost.py.

Each end of the interval [q15, q85] is moved on the log1p scale, separately per forecast day h:
- lower end: down by the conformal 85% quantile of log1p(q15) - log1p(y) over the calibration rows
- upper end: up by the conformal 85% quantile of log1p(y) - log1p(q85)
A negative shift narrows the interval. Calibration rows must have target days on or before the
forecast origin (known at that time).
"""
import numpy as np
import pandas as pd

ALPHA = 0.3
MIN_CAL = 60  # calibration rows per forecast day (3 origins x 20 series)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n)))


def cqr_shifts(cal: pd.DataFrame, level: float = 1 - ALPHA / 2, min_cal: int = MIN_CAL) -> pd.DataFrame:
    """cal: rows with columns h, y, q15, q85. Returns per h the shifts s_lo, s_hi and the row count n
    (shifts NaN where fewer than min_cal rows)."""
    ly, llo, lhi = np.log1p(cal["y"]), np.log1p(cal["q15"]), np.log1p(cal["q85"])
    d = pd.DataFrame({"h": cal["h"].values, "lo": (llo - ly).values, "hi": (ly - lhi).values})
    rows = []
    for h, g in d.groupby("h"):
        ok = len(g) >= min_cal
        rows.append({"h": h, "n": len(g),
                     "s_lo": conformal_quantile(g["lo"].values, level) if ok else np.nan,
                     "s_hi": conformal_quantile(g["hi"].values, level) if ok else np.nan})
    return pd.DataFrame(rows).set_index("h")


def apply_shifts(q15, q85, s_lo, s_hi):
    lo = np.expm1(np.log1p(np.asarray(q15, float)) - np.nan_to_num(s_lo))
    hi = np.expm1(np.log1p(np.asarray(q85, float)) + np.nan_to_num(s_hi))
    return np.clip(lo, 0, None), hi
