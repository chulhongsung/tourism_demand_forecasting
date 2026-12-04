"""Calendar features for Hong Kong inbound arrivals: Mainland China and Hong Kong holidays."""
import datetime as dt
from pathlib import Path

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
# Hong Kong long-block features and the overlap with Mainland long blocks (--hk-block).
HK_BLOCK_COLS = [
    "hk_block_len", "hk_block_pos", "hk_block_rem", "hk_block_frac", "hk_long_block",
    "hk_days_to_long", "hk_days_since_long", "hol_overlap", "hk_block_cn_share",
]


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


def build_calendar(start, end, hk_general: bool = False) -> pd.DataFrame:
    """One row per day in [start, end] with features that are all known in advance.

    hk_general: use all Hong Kong general holidays (the 'optional' category of the holidays
    package adds Good Friday, the day after it and the like), not only the statutory ones.
    """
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
    hk_years = range(idx[0].year, idx[-1].year + 1)
    hk = holidays.HK(years=hk_years, categories=("public", "optional")) if hk_general else holidays.HK(years=hk_years)
    cal["hk_holiday"] = np.array([d.date() in hk for d in idx], dtype=int)
    cal["hk_off"] = ((cal["hk_holiday"] == 1) | (cal["dow"] >= 5)).astype(int)
    cal["hk_days_to_hol"] = _days_to(cal["hk_holiday"].values)
    cal["hk_days_since_hol"] = _days_since(cal["hk_holiday"].values)

    # Position inside each run of consecutive Hong Kong days off (weekends + holidays), the same
    # way as for the Mainland, plus where the two calendars overlap (used by --hk-block).
    hk_run = (cal["hk_off"] != cal["hk_off"].shift()).cumsum()
    hk_len = cal.groupby(hk_run)["hk_off"].transform("size")
    hk_pos = cal.groupby(hk_run).cumcount() + 1
    is_hk_off = cal["hk_off"] == 1
    cal["hk_block_len"] = np.where(is_hk_off, hk_len, 0)
    cal["hk_block_pos"] = np.where(is_hk_off, hk_pos, 0)
    cal["hk_block_rem"] = np.where(is_hk_off, hk_len - hk_pos, 0)
    cal["hk_block_frac"] = np.where(is_hk_off, hk_pos / hk_len, 0.0)
    cal["hk_long_block"] = (is_hk_off & (hk_len >= 3)).astype(int)
    cal["hk_days_to_long"] = _days_to(cal["hk_long_block"].values)
    cal["hk_days_since_long"] = _days_since(cal["hk_long_block"].values)
    # 0 = neither, 1 = Hong Kong long block only, 2 = Mainland long block only, 3 = both.
    cal["hol_overlap"] = cal["hk_long_block"] + 2 * cal["cn_long_block"]
    # Share of a Hong Kong long block's days that are also inside a Mainland long block.
    share = cal["cn_long_block"].groupby(hk_run).transform("mean")
    cal["hk_block_cn_share"] = np.where(cal["hk_long_block"] == 1, share, 0.0)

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


# Canton Fair (China Import and Export Fair, Guangzhou): three 5-day phases per session.
# Confirmed for the 139th (spring 2026) and 140th (autumn 2026) sessions from official notices;
# 2023-2025 follow the same schedule (the Other arrivals via XRL / Shenzhen Bay peak at the end
# of phases 1 and 2 on these dates every year). Spring 2027: phase 1 (Apr 15-19) is the expected
# date in public listings, phases 2-3 assume the usual pattern; re-check once announced.
def _canton_sessions():
    out = []
    for y in range(2023, 2028):
        out.append([(f"{y}-04-15", f"{y}-04-19"), (f"{y}-04-23", f"{y}-04-27"), (f"{y}-05-01", f"{y}-05-05")])
        out.append([(f"{y}-10-15", f"{y}-10-19"), (f"{y}-10-23", f"{y}-10-27"), (f"{y}-10-31", f"{y}-11-04")])
    return [[(pd.Timestamp(a), pd.Timestamp(b)) for a, b in s] for s in out]


CANTON_SESSIONS = _canton_sessions()
CANTON_COLS = ["cf_phase", "cf_day", "cf_days_to_end", "cf_days_since_end", "cf_session_day"]
CF_CAP = 15


def canton_calendar(start, end) -> pd.DataFrame:
    """Canton Fair features per day, all known in advance.

    cf_phase: 1-3 on a fair day, else 0. cf_day: day within the phase (1-5). cf_days_to_end /
    cf_days_since_end: days to the next / since the last phase end (capped at 15; the exodus of
    overseas buyers to Hong Kong peaks around phase ends). cf_session_day: days since the session's
    first day, from -7 to 27, else NaN.
    """
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    cal = pd.DataFrame(index=idx)
    cal["cf_phase"], cal["cf_day"] = 0, 0
    cal["cf_session_day"] = np.nan
    ends = []
    for session in CANTON_SESSIONS:
        first = session[0][0]
        rel = (idx - first).days
        near = (rel >= -7) & (rel <= 27)
        cal.loc[near, "cf_session_day"] = rel[near]
        for k, (a, b) in enumerate(session, 1):
            days = (idx >= a) & (idx <= b)
            cal.loc[days, "cf_phase"] = k
            cal.loc[days, "cf_day"] = (idx[days] - a).days + 1
            ends.append(b)
    ends = pd.DatetimeIndex(sorted(ends))
    nxt = ends.searchsorted(idx, side="left")
    prv = ends.searchsorted(idx, side="right") - 1
    to_end = [(ends[i] - d).days if i < len(ends) else CF_CAP for i, d in zip(nxt, idx)]
    since = [(d - ends[i]).days if i >= 0 else CF_CAP for i, d in zip(prv, idx)]
    cal["cf_days_to_end"] = np.minimum(to_end, CF_CAP)
    cal["cf_days_since_end"] = np.minimum(since, CF_CAP)
    return cal


# Year-end week: overseas ('Other') visitors peak between Christmas and New Year every year, and
# the model under-forecasts them (scaled bias about -1 to -3 on Dec 26-31 in all three seasons).
YEAREND_COLS = ["ye_week", "ye_day"]


def yearend_calendar(start, end) -> pd.DataFrame:
    """ye_week: 1 from Dec 24 to Jan 1. ye_day: days since Dec 24, from -7 to 15, else NaN."""
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    cal = pd.DataFrame(index=idx)
    anchor = pd.to_datetime([f"{y - (1 if m == 1 else 0)}-12-24" for y, m in zip(idx.year, idx.month)])
    rel = np.asarray((idx - anchor).days, dtype=float)
    rel[(rel < -7) | (rel > 15)] = np.nan
    cal["ye_day"] = rel
    cal["ye_week"] = ((rel >= 0) & (rel <= 8)).astype(int)
    return cal


# Recurring Hong Kong events (marathon, Sevens, International Races) and large concerts, from the
# event survey shared on 2026-12-03 (source column = its event id). One feature per type: days
# since the first event day, from -EV_PRE to (last day - first day) + EV_POST, else NaN.
EVENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "external" / "events_recurring.csv"
EVENT_TYPES = ["marathon", "sevens", "hkir", "concert"]
EVENT_COLS = [f"ev_{t}_rel" for t in EVENT_TYPES]
EV_PRE, EV_POST = 3, 2


def event_calendar(start, end, path=EVENTS_PATH) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    ev = pd.read_csv(path, parse_dates=["start", "end"])
    cal = pd.DataFrame(np.nan, index=idx, columns=EVENT_COLS)
    for t in EVENT_TYPES:
        col = f"ev_{t}_rel"
        for _, e in ev[ev["type"] == t].iterrows():
            lo, hi = e["start"] - pd.Timedelta(days=EV_PRE), e["end"] + pd.Timedelta(days=EV_POST)
            days = (idx >= lo) & (idx <= hi)
            cal.loc[days, col] = (idx[days] - e["start"]).days
    return cal
