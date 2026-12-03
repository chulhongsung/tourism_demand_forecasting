"""Feature panel for a global, multi-horizon model.

One row = (series, forecast origin t, horizon h). Everything on the lag side uses data up to
and including day t only; everything on the calendar side describes the target day t+h and is
known in advance. The model predicts log1p(y[t+h]) minus a same-weekday baseline, so trees
learn deviations (holidays, drift) rather than levels they cannot extrapolate.
"""
import numpy as np
import pandas as pd

from tfc.calendar import CANTON_COLS, HK_BLOCK_COLS, YEAREND_COLS, build_calendar, canton_calendar, holiday_keys, yearend_calendar

HORIZONS = range(1, 16)
N_LAGS = 14
# Ordered future-calendar features (--cal-window / --cal-path), see calendar_window_features.
WIN_VARS = ["cn_off", "cn_long_block", "hk_holiday"]
PATH_COLS = ["btw_cn_off", "btw_cn_long", "btw_hk_hol", "btw_last_long", "aft_cn_long", "aft_hk_hol"]


def window_columns(k: int) -> list:
    """Target-centred window: <var>_m<j> = value j days before the target day, <var>_p<j> = after."""
    return [f"{v}_{side}{j}" for v in WIN_VARS for side in ("m", "p") for j in range(1, k + 1)]


def calendar_window_features(dates: pd.DatetimeIndex, h: int, k: int, path: bool, hk_general: bool,
                             max_h: int) -> dict:
    """Ordered calendar of the days around the target day and between origin and target.

    For origin t (each day in `dates`) and horizon h:
      window (k > 0): WIN_VARS at target-k .. target-1 and target+1 .. target+k, one column per
        position, so the trees see where in the neighbourhood the days off fall. Aligned on the
        target day, so the same pattern lands in the same column for every h.
      path: btw_* = counts over the days strictly between origin and target (t+1 .. t+h-1),
        btw_last_long = days from the last Mainland long-block day in that span to the target
        (0 if none), aft_* = counts over t+h+1 .. t+max_h (the rest of the 15-day window).
    All of it is calendar only, known in advance.
    """
    pad = max(k, 1)
    cal = build_calendar(dates[0] - pd.Timedelta(days=pad), dates[-1] + pd.Timedelta(days=max_h + pad),
                         hk_general=hk_general)
    n = len(dates)
    tpos = np.arange(n) + pad + h            # row of the target day in cal
    out = {}
    for v in WIN_VARS:
        a = cal[v].values.astype(float)
        for j in range(1, k + 1):
            out[f"{v}_m{j}"] = a[tpos - j]
            out[f"{v}_p{j}"] = a[tpos + j]
    if path:
        opos = np.arange(n) + pad             # row of the origin day
        def span(v, lo, hi):                  # sum over cal rows lo+1 .. hi
            cs = np.concatenate([[0.0], np.cumsum(cal[v].values.astype(float))])
            return cs[hi + 1] - cs[lo + 1]
        out["btw_cn_off"] = span("cn_off", opos, tpos - 1)
        out["btw_cn_long"] = span("cn_long_block", opos, tpos - 1)
        out["btw_hk_hol"] = span("hk_holiday", opos, tpos - 1)
        long_ = cal["cn_long_block"].values
        last = np.zeros(n)
        for d in range(1, h):                 # nearest long-block day before the target, within the span
            hit = (last == 0) & (long_[tpos - d] == 1)
            last[hit] = d
        out["btw_last_long"] = last
        out["aft_cn_long"] = span("cn_long_block", tpos, opos + max_h)
        out["aft_hk_hol"] = span("hk_holiday", tpos, opos + max_h)
    return out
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


def holiday_analogs(wide: pd.DataFrame, n_ahead: int) -> dict:
    """Last year's (and the year before's) holiday uplift on the matching day, per series.

    The uplift of a day is log1p(y) minus the median log1p(y) of the four same weekdays before it.
    For a day with a holiday key (see tfc.calendar.holiday_keys) the matching day is the one with
    the same key about a year (two years) earlier. Arrays cover the observed days plus n_ahead
    days, so a target day t+h reads the value for its own date. Matching days are always more than
    300 days back, hence observed at any origin used here.
    """
    dates = pd.date_range(wide.index[0], wide.index[-1] + pd.Timedelta(days=n_ahead), freq="D")
    logy = np.log1p(wide.reindex(dates).values.astype(float))
    stack = np.stack([_shift(logy, 7 * i) for i in range(1, 5)])
    with np.errstate(all="ignore"):
        uplift = logy - np.nanmedian(stack, axis=0)
    keys = holiday_keys(dates[0], dates[-1]).reindex(dates)
    pos = {d: i for i, d in enumerate(dates)}
    by_key = {}
    for d, k in keys.dropna().items():
        by_key.setdefault(k, []).append(d)
    out = {}
    for years, name in [(1, "hol_uplift_1y"), (2, "hol_uplift_2y")]:
        arr = np.full_like(uplift, np.nan)
        for k, days in by_key.items():
            for d in days:
                target = d - pd.Timedelta(days=364 * years)
                cands = [c for c in days if abs((c - target).days) <= 40]
                if cands:
                    c = min(cands, key=lambda c: abs((c - target).days))
                    arr[pos[d]] = uplift[pos[c]]
        out[name] = arr
    out["hol_key"] = keys.notna().values.astype(float)
    return out


def fourier_columns(k: int) -> list:
    return [f"{fn}_{p}{i}" for p in ("year", "week") for i in range(1, k + 1) for fn in ("sin", "cos")]


def build_panel(wide: pd.DataFrame, horizons=HORIZONS, analog: bool = False, canton: bool = False,
                fourier: int = 0, yearend: bool = False, hk_general: bool = False,
                hk_block: bool = False, cal_window: int = 0, cal_path: bool = False) -> pd.DataFrame:
    dates, series = wide.index, list(wide.columns)
    n_days, n_series = wide.shape
    y = wide.values.astype(float)
    logy = np.log1p(y)
    cal = build_calendar(dates[0], dates[-1] + pd.Timedelta(days=max(horizons)), hk_general=hk_general)
    special = cal["special"].values[:n_days].astype(float)
    cf = canton_calendar(cal.index[0], cal.index[-1]) if canton else None
    ye = yearend_calendar(cal.index[0], cal.index[-1]) if yearend else None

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

    analogs = holiday_analogs(wide, max(horizons)) if analog else None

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
        if analogs is not None:
            for name in ["hol_uplift_1y", "hol_uplift_2y"]:
                f[name] = flat(analogs[name][h: h + n_days])
            f["hol_key"] = analogs["hol_key"][h: h + n_days][t_idx]
            with np.errstate(all="ignore"):
                f["hol_uplift_mean"] = np.nanmean(np.stack([f["hol_uplift_1y"], f["hol_uplift_2y"]]), axis=0)
        cal_h = cal.iloc[h: h + n_days]  # calendar of the target day for each origin
        for c in CAL_COLS + (HK_BLOCK_COLS if hk_block else []):
            f[c] = cal_h[c].values[t_idx]
        if fourier:
            # Fourier terms of the target day: smooth annual and weekly seasonality, so the trees
            # get a continuous position in the year / week instead of only month, doy and dow.
            doy = (cal_h.index.dayofyear.values - 1) / 365.25
            dow = cal_h.index.dayofweek.values / 7.0
            for i in range(1, fourier + 1):
                for p, t in (("year", doy), ("week", dow)):
                    f[f"sin_{p}{i}"] = np.sin(2 * np.pi * i * t)[t_idx]
                    f[f"cos_{p}{i}"] = np.cos(2 * np.pi * i * t)[t_idx]
        if cal_window or cal_path:
            for c, a in calendar_window_features(dates, h, cal_window, cal_path, hk_general,
                                                 max(horizons)).items():
                f[c] = a[t_idx]
        if ye is not None:
            ye_h = ye.iloc[h: h + n_days]
            for c in YEAREND_COLS:
                f[c] = ye_h[c].values[t_idx]
        if cf is not None:
            cf_h = cf.iloc[h: h + n_days]
            for c in CANTON_COLS:
                f[c] = cf_h[c].values[t_idx]
        frames.append(pd.DataFrame(f))
    panel = pd.concat(frames, ignore_index=True)
    return panel[panel["base"].notna()].reset_index(drop=True)


FEATURES = (
    ["series_id", "h", "is_mainland", "level", "mean7_rel", "std28", "zeros28", "base_rel",
     "ref_special", "spec7", "spec28"]
    + [f"lag{k}_rel" for k in range(N_LAGS)] + CAL_COLS
)
ANALOG_FEATURES = ["hol_key", "hol_uplift_1y", "hol_uplift_2y", "hol_uplift_mean"]
