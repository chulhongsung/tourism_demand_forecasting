"""Calendar features for Hong Kong inbound arrivals: Mainland China and Hong Kong holidays."""
import datetime as dt

import chinese_calendar as cc
import holidays
import numpy as np
import pandas as pd

# Lunar New Year's Day (the Mainland Spring Festival block moves around it).
CNY_DATES = pd.to_datetime(["2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06"])
CN_HOLIDAY_CODES = {
    "New Year's Day": 1, "Spring Festival": 2, "Tomb-sweeping Day": 3, "Labour Day": 4,
    "Dragon Boat Festival": 5, "Mid-autumn Festival": 6, "National Day": 7,
}
CAP = 30  # days-to / days-since features are capped here


def _days_since(flag: np.ndarray) -> np.ndarray:
    out, last = np.full(len(flag), CAP, dtype=float), None
    for i, f in enumerate(flag):
        if f:
            last = i
        if last is not None:
            out[i] = min(i - last, CAP)
    return out


def _days_to(flag: np.ndarray) -> np.ndarray:
    return _days_since(flag[::-1])[::-1]


def build_calendar(start, end) -> pd.DataFrame:
    """One row per day in [start, end] with features that are all known in advance."""
    pad = pd.Timedelta(days=CAP + 10)
    idx = pd.date_range(pd.Timestamp(start) - pad, pd.Timestamp(end) + pad, freq="D")
    cal = pd.DataFrame(index=idx)
    cal["dow"] = idx.dayofweek
    cal["dom"] = idx.day
    cal["month"] = idx.month
    cal["doy"] = idx.dayofyear

    # Mainland China: days off (weekends + legal holidays), named holidays, make-up workdays.
    off, legal, makeup, code = [], [], [], []
    for d in idx:
        day = dt.date(d.year, d.month, d.day)
        is_off, name = cc.get_holiday_detail(day)
        off.append(is_off)
        legal.append(bool(is_off and name))
        makeup.append(bool(not is_off and d.dayofweek >= 5))
        code.append(CN_HOLIDAY_CODES.get(name, 0) if is_off and name else 0)
    cal["cn_off"] = np.array(off, dtype=int)
    cal["cn_legal"] = np.array(legal, dtype=int)
    cal["cn_makeup"] = np.array(makeup, dtype=int)
    cal["cn_holiday_code"] = code

    # Position inside each run of consecutive Mainland days off (a normal weekend is a run of 2).
    run_id = (cal["cn_off"] != cal["cn_off"].shift()).cumsum()
    run_len = cal.groupby(run_id)["cn_off"].transform("size")
    run_pos = cal.groupby(run_id).cumcount() + 1
    cal["cn_block_len"] = np.where(cal["cn_off"] == 1, run_len, 0)
    cal["cn_block_pos"] = np.where(cal["cn_off"] == 1, run_pos, 0)
    cal["cn_block_rem"] = np.where(cal["cn_off"] == 1, run_len - run_pos, 0)
    cal["cn_long_block"] = ((cal["cn_off"] == 1) & (run_len >= 3)).astype(int)
    cal["cn_days_to_long"] = _days_to(cal["cn_long_block"].values)
    cal["cn_days_since_long"] = _days_since(cal["cn_long_block"].values)

    # Hong Kong general holidays.
    hk = holidays.HK(years=range(idx[0].year, idx[-1].year + 1))
    cal["hk_holiday"] = np.array([d.date() in hk for d in idx], dtype=int)
    cal["hk_off"] = ((cal["hk_holiday"] == 1) | (cal["dow"] >= 5)).astype(int)
    cal["hk_days_to_hol"] = _days_to(cal["hk_holiday"].values)
    cal["hk_days_since_hol"] = _days_since(cal["hk_holiday"].values)

    # Days relative to Lunar New Year (NaN when far away).
    rel = np.full(len(idx), np.nan)
    for cny in CNY_DATES:
        delta = (idx - cny).days.values
        near = (delta >= -25) & (delta <= 40)
        rel[near] = delta[near]
    cal["cny_rel"] = rel

    # A day that is "not an ordinary day": used to flag contaminated reference weeks.
    cal["special"] = ((cal["cn_long_block"] == 1) | (cal["hk_holiday"] == 1) | (cal["cn_makeup"] == 1)).astype(int)
    return cal.loc[pd.Timestamp(start):pd.Timestamp(end)]


WINDOW = 3  # days before / after a Mainland long block that get their own key


def holiday_keys(start, end) -> pd.Series:
    """A key per day that is the same for 'the same day' of a holiday in different years.

    Inside a Mainland long block (3+ days off): 'cn<code>_in<pos>' (code = the holiday the block
    is for, pos = day of the block). Up to WINDOW days before / after it: 'cn<code>_pre<k>' /
    'cn<code>_post<k>'. A Hong Kong holiday outside such a block: 'hk_<name>' (and the next day
    'hk_<name>_post1'). Other days: None. Used to find last year's matching day.
    """
    cal = build_calendar(pd.Timestamp(start) - pd.Timedelta(days=WINDOW + 1),
                         pd.Timestamp(end) + pd.Timedelta(days=WINDOW + 1))
    keys = pd.Series([None] * len(cal), index=cal.index, dtype=object)
    run_id = (cal["cn_off"] != cal["cn_off"].shift()).cumsum()
    for _, block in cal[cal["cn_long_block"] == 1].groupby(run_id[cal["cn_long_block"] == 1]):
        code = int(block["cn_holiday_code"].max())
        if code == 0:
            continue
        first, last = block.index[0], block.index[-1]
        for k in range(1, WINDOW + 1):
            for d, key in [(first - pd.Timedelta(days=k), f"cn{code}_pre{k}"),
                           (last + pd.Timedelta(days=k), f"cn{code}_post{k}")]:
                if d in keys.index and keys[d] is None:
                    keys[d] = key
        for pos, d in enumerate(block.index, 1):
            keys[d] = f"cn{code}_in{pos}"
    hk = holidays.HK(years=range(cal.index[0].year, cal.index[-1].year + 1))
    for day, name in hk.items():
        d = pd.Timestamp(day)
        if d in keys.index and (keys[d] is None or "_in" not in keys[d]):
            keys[d] = f"hk_{name}"
            nxt = d + pd.Timedelta(days=1)
            if nxt in keys.index and keys[nxt] is None:
                keys[nxt] = f"hk_{name}_post1"
    return keys.loc[pd.Timestamp(start):pd.Timestamp(end)]
