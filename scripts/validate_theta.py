"""Rolling-origin validation of the Theta method, per series, on the same origins as the tree runs.

Standard Theta (Assimakopoulos & Nikolopoulos 2000) in the form of Hyndman & Billah (2003), as in
R forecast::thetaf: classical multiplicative weekly decomposition (period 7), simple exponential
smoothing of the seasonally adjusted series (alpha by least squares) plus half the slope of its
linear trend, then reseasonalised. It uses only the past values of each series (no calendar
covariates). It is deterministic: no random numbers are drawn.

Each series is fitted on the last --window days up to the origin. Closures (a zero on a series that
normally has traffic) are replaced by the value a week earlier.

Modes
  python -m scripts.validate_theta --season 2526|2425|2324 [--window W] [--tag theta]
      takes the origins, actuals and MASE scales from the season's XGBoost run
      (reports/validation_predictions[_s2425|_s2324].csv) and writes
      reports/validation_predictions[_s2425|_s2324]_<tag>.csv in the same format, with the Theta
      forecast in the 'xgb' column, so scripts.compare_seasons can score and ensemble it.
  python -m scripts.validate_theta --tune --windows 56,112,182,364
      scores windows on the weekly origins 2025-05-03 .. 2025-11-15 (before every evaluation
      origin) and prints MASE, to choose --window without looking at the evaluation seasons.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from tfc.data import load_wide

H, M = 15, 7
SEASON_PREFIX = {"2526": "", "2425": "_s2425", "2324": "_s2324"}


def clean_closures(wide: pd.DataFrame) -> pd.DataFrame:
    level = wide.rolling(28, min_periods=14).mean().shift(1)
    closure = (wide == 0) & (level > 20)
    out = wide.copy()
    for _ in range(3):
        out = out.mask(closure, out.shift(7))
    return out


def _ses_sse(alpha, y):
    level, sse = y[0], 0.0
    for v in y[1:]:
        e = v - level
        sse += e * e
        level += alpha * e
    return sse


def theta_forecast(y: np.ndarray, h: int = H, m: int = M) -> np.ndarray:
    """Theta forecast of the next h values of y (1-D, no NaN)."""
    n = len(y)
    pos = np.arange(n + h) % m
    # Classical multiplicative decomposition: ratio to the centred 7-day moving average.
    ma = pd.Series(y).rolling(m, center=True).mean().values
    with np.errstate(all="ignore"):
        ratio = y / ma
    season = np.array([np.nanmean(ratio[(pos[:n] == k) & (ma > 0)]) for k in range(m)])
    if not np.all(np.isfinite(season)) or np.any(season <= 0):
        season = np.ones(m)
    season /= season.mean()
    yd = y / season[pos[:n]]
    slope = np.polyfit(np.arange(n), yd, 1)[0]
    alpha = minimize_scalar(_ses_sse, bounds=(0.01, 0.99), args=(yd,), method="bounded",
                            options={"xatol": 1e-6}).x
    level = yd[0]
    for v in yd[1:]:
        level += alpha * (v - level)
    steps = np.arange(1, h + 1)
    fc = level + slope / 2 * (steps - 1 + 1 / alpha - (1 - alpha) ** n / alpha)
    return np.clip(fc * season[pos[n:]], 0, None)


def forecast_origin(clean: pd.DataFrame, origin: pd.Timestamp, window: int) -> pd.DataFrame:
    hist = clean.loc[:origin].iloc[-window:]
    days = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
    rows = []
    for s in clean.columns:
        y = hist[s].dropna().values.astype(float)
        fc = theta_forecast(y) if len(y) >= 2 * M else np.full(H, np.nan)
        rows.append(pd.DataFrame({"origin": origin, "target_date": days, "series": s,
                                  "h": np.arange(1, H + 1), "theta": fc}))
    return pd.concat(rows, ignore_index=True)


def tune(wide, clean, windows):
    origins = pd.date_range("2025-05-03", "2025-11-15", freq="7D")
    out = {}
    for w in windows:
        per = []
        for o in origins:
            f = forecast_origin(clean, o, w)
            f = f[f["h"].between(2, 15)]
            hist = wide.loc[:o]
            scale7 = hist.diff(7).abs().mean()
            y = wide.stack().rename("y")
            f = f.join(y, on=["target_date", "series"]).dropna(subset=["y"])
            ae = (f["theta"] - f["y"]).abs().groupby(f["series"]).mean()
            per.append((ae / scale7.reindex(ae.index)).mean())
        out[w] = np.mean(per)
        print(f"window {w:4d}: MASE (naive-7) {out[w]:.4f}  ({len(origins)} origins)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2526", choices=list(SEASON_PREFIX))
    ap.add_argument("--window", type=int, default=364, help="days of history per fit")
    ap.add_argument("--tag", default="theta")
    ap.add_argument("--base", default=None,
                    help="tag of a validate_xgb run to take origins / actuals from (overrides --season)")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--windows", default="56,112,182,364")
    args = ap.parse_args()

    wide = load_wide()
    clean = clean_closures(wide)
    if args.tune:
        tune(wide, clean, [int(w) for w in args.windows.split(",")])
        return

    prefix = f"_{args.base}" if args.base else SEASON_PREFIX[args.season]
    base = pd.read_csv(f"reports/validation_predictions{prefix}.csv", parse_dates=["origin", "target_date"])
    fc = pd.concat([forecast_origin(clean, o, args.window) for o in sorted(base["origin"].unique())])
    out = base.drop(columns="xgb").merge(fc, on=["origin", "target_date", "series", "h"], how="left")
    out = out.rename(columns={"theta": "xgb"})[base.columns]
    path = f"reports/validation_predictions{prefix}_{args.tag}.csv"
    out.to_csv(path, index=False)
    print(f"{path}: {out['origin'].nunique()} origins, {out['xgb'].isna().sum()} missing forecasts")


if __name__ == "__main__":
    main()
