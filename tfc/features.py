"""Feature panel for a global, multi-horizon model.

One row = (series, forecast origin t, horizon h). Everything on the lag side uses data up to
and including day t only; everything on the calendar side describes the target day t+h and is
known in advance. The model predicts log1p(y[t+h]) minus a same-weekday baseline, so trees
learn deviations (holidays, drift) rather than levels they cannot extrapolate.
"""
import numpy as np
import pandas as pd

from tfc.calendar import build_calendar

HORIZONS = range(1, 16)
N_LAGS = 14
CAL_COLS = [
    "dow", "dom", "month", "doy", "cn_off", "cn_legal", "cn_makeup", "cn_holiday_code",
    "cn_block_len", "cn_block_pos", "cn_block_rem", "cn_long_block", "cn_days_to_long",
    "cn_days_since_long", "hk_holiday", "hk_off", "hk_days_to_hol", "hk_days_since_hol", "cny_rel",
]


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """Rows moved down by k (value at row t becomes the value from row t-k)."""
    if k == 0:
        return a
    out = np.full_like(a, np.nan, dtype=float)
    out[k:] = a[:-k]
    return out


def build_panel(wide: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    dates, series = wide.index, list(wide.columns)
    n_days, n_series = wide.shape
    y = wide.values.astype(float)
    logy = np.log1p(y)
    cal = build_calendar(dates[0], dates[-1] + pd.Timedelta(days=max(horizons)))
    special = cal["special"].values[:n_days].astype(float)

    level = np.log1p(wide.rolling(28, min_periods=14).mean().values)
    mean7 = np.log1p(wide.rolling(7, min_periods=4).mean().values)
    std28 = pd.DataFrame(logy).rolling(28, min_periods=14).std().values
    zeros28 = (wide == 0).rolling(28, min_periods=1).sum().values
    spec7 = pd.Series(special).rolling(7, min_periods=1).sum().values
    spec28 = pd.Series(special).rolling(28, min_periods=1).sum().values
    lags = {k: _shift(logy, k) - level for k in range(N_LAGS)}

    # Baseline for a target r days short of a whole number of weeks ahead: median of the last
    # four observed values on the target's weekday (rows t-r, t-r-7, t-r-14, t-r-21).
    base, ref_special = {}, {}
    for r in range(7):
        stack = np.stack([_shift(logy, r + 7 * i) for i in range(4)])
        with np.errstate(all="ignore"):
            base[r] = np.nanmedian(stack, axis=0)
        ref_special[r] = np.nansum(np.stack([_shift(special[:, None], r + 7 * i) for i in range(4)]), axis=0)[:, 0]

    t_idx = np.repeat(np.arange(n_days), n_series)
    s_idx = np.tile(np.arange(n_series), n_days)
    flat = lambda a: a.reshape(-1)  # (days, series) -> rows ordered like t_idx / s_idx
    frames = []
    for h in horizons:
        r = (-h) % 7
        target = np.full((n_days, n_series), np.nan)
        target[: n_days - h] = logy[h:]
        f = {
            "origin": dates[t_idx], "target_date": dates[t_idx] + pd.Timedelta(days=h),
            "series": np.array(series)[s_idx], "series_id": s_idx, "h": h,
            "is_mainland": np.array([s.endswith("Mainland") for s in series], dtype=int)[s_idx],
            "level": flat(level), "mean7_rel": flat(mean7 - level), "std28": flat(std28),
            "zeros28": flat(zeros28), "base": flat(base[r]), "base_rel": flat(base[r] - level),
            "ref_special": ref_special[r][t_idx], "spec7": spec7[t_idx], "spec28": spec28[t_idx],
            "y": np.expm1(flat(target)), "resid": flat(target - base[r]),
        }
        for k in range(N_LAGS):
            f[f"lag{k}_rel"] = flat(lags[k])
        cal_h = cal.iloc[h: h + n_days]  # calendar of the target day for each origin
        for c in CAL_COLS:
            f[c] = cal_h[c].values[t_idx]
        frames.append(pd.DataFrame(f))
    panel = pd.concat(frames, ignore_index=True)
    return panel[panel["base"].notna()].reset_index(drop=True)


FEATURES = (
    ["series_id", "h", "is_mainland", "level", "mean7_rel", "std28", "zeros28", "base_rel",
     "ref_special", "spec7", "spec28"]
    + [f"lag{k}_rel" for k in range(N_LAGS)] + CAL_COLS
)
