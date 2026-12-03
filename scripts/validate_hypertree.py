"""Rolling-origin validation of a Hyper-Tree-AR model, on the same protocol as scripts/validate_xgb.py.

Hyper-Trees (https://github.com/StatMixedML/Hyper-Trees, package ``hypertrees-forecasting``) use
LightGBM to predict the coefficients of an AR(p) model from features, and the AR(p) model then
produces the forecasts recursively:  log1p(y_t) = sum_i phi_i(x_t) * log1p(y_{t-i}).
Here x_t is the series id and the calendar of day t (Mainland / Hong Kong holidays etc.), so the
AR dynamics can differ on holidays, weekends and between series. One global model for all 20 series.

Each series is centred on its mean log level over the 56 days before each fit, so the AR acts on
deviations from the recent level; on raw log levels (~10) small coefficient errors compound over
the 15 recursive steps and the forecasts blow up. linear_tree is off for the same reason.
p=56 was chosen on 9 of the 52 origins (p=7..112 tried; p>=56 is best, p=112 diverges).

Same 52 weekly origins as validate_xgb, refit every 4 folds, forecast T+1..T+15, score T+2..T+15.
Closure days (a zero on a series that normally has traffic) are replaced in the model's input
history by the value one week earlier, because an AR model would otherwise carry the zero forward.
They stay in the evaluation.

Run from the repository root:  python -m scripts.validate_hypertree
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
from hypertrees.models import HyperTreeAR

from tfc.calendar import build_calendar
from tfc.data import load_wide
from tfc.seed import set_seed

warnings.filterwarnings("ignore")

H = 15
CAL = ["dow", "month", "doy", "cn_off", "cn_legal", "cn_makeup", "cn_holiday_code", "cn_block_len",
       "cn_block_pos", "cn_block_rem", "cn_long_block", "cn_days_to_long", "cn_days_since_long",
       "hk_holiday", "hk_off", "hk_days_to_hol", "hk_days_since_hol", "cny_rel"]
FEATURES = ["series_num", "is_mainland"] + CAL


def clean_closures(wide: pd.DataFrame) -> pd.DataFrame:
    level = wide.rolling(28, min_periods=14).mean().shift(1)
    closure = (wide == 0) & (level > 20)
    out = wide.copy()
    for _ in range(3):  # a closure can follow a closure one week earlier
        out = out.mask(closure, out.shift(7))
    return out


def long_frame(wide: pd.DataFrame, cal: pd.DataFrame, series: list) -> pd.DataFrame:
    df = wide.stack().rename("value").reset_index()
    df.columns = ["date", "series_id", "value"]
    df["value"] = np.log1p(df["value"].clip(lower=0))
    return add_features(df, cal, series)


def add_features(df: pd.DataFrame, cal: pd.DataFrame, series: list) -> pd.DataFrame:
    df = df.merge(cal[CAL], left_on="date", right_index=True, how="left")
    df["series_num"] = df["series_id"].map({s: i for i, s in enumerate(series)})
    df["is_mainland"] = df["series_id"].str.endswith("Mainland").astype(int)
    order = {s: i for i, s in enumerate(series)}
    df = df.assign(_o=df["series_id"].map(order)).sort_values(["_o", "date"]).drop(columns="_o")
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--train-start", default="2023-03-01", help="every series is open from 2023-02-06")
    ap.add_argument("--p", type=int, default=56)
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--linear-tree", action="store_true")
    ap.add_argument("--center", default="recent", choices=["none", "recent"],
                    help="recent: subtract each series' mean log level over the 56 days before the fit")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="constant added after centring, so the AR lags carry a level the "
                         "coefficients can scale up or down on holidays")
    ap.add_argument("--origins", default="", help="comma-separated origins (overrides --folds)")
    ap.add_argument("--seed", type=int, default=0, help="LightGBM seed of the Hyper-Tree")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    set_seed(args.seed)

    raw = load_wide().loc[args.train_start:]
    series = list(raw.columns)
    cal = build_calendar(raw.index[0], raw.index[-1] + pd.Timedelta(days=H))
    data = long_frame(clean_closures(raw), cal, series)
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k)
               for k in range(args.folds)][::-1]
    if args.origins:
        origins = [pd.Timestamp(o) for o in args.origins.split(",")]
    lgb_params = {"learning_rate": args.lr, "num_leaves": 31, "min_data_in_leaf": 50,
                  "feature_fraction": 0.8, "lambda_l2": 1.0, "linear_tree": args.linear_tree}

    rows, model, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        if model is None or i % args.retrain_every == 0:
            # Centre each series on its recent level so the AR coefficients act on deviations
            # (an AR without intercept on raw log levels of ~10 is very sensitive to the coefficients).
            past = data[(data["date"] <= origin) & (data["date"] > origin - pd.Timedelta(days=56))]
            center = past.groupby("series_id")["value"].mean() if args.center == "recent" else \
                pd.Series(0.0, index=series)
            center = center - args.offset
            model = HyperTreeAR(p=args.p, freq="D", fcst_h=H, loss_fn=nn.MSELoss())
            train = data[data["date"] <= origin].copy()
            train["value"] -= train["series_id"].map(center)
            model.train(lgb_params=lgb_params, num_iterations=args.rounds,
                        train_data=train[["series_id", "date", "value"] + FEATURES], seed=args.seed)
        hist = data[data["date"] <= origin].copy()
        hist["value"] -= hist["series_id"].map(center)
        model.set_forecast_origin(hist[["series_id", "date", "value"]])
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
        test = add_features(pd.DataFrame([(d, s) for s in series for d in days], columns=["date", "series_id"]),
                            cal, series)
        fc = model.forecast(test_data=test[["series_id", "date"] + FEATURES])
        fc["hypertree"] = np.clip(np.expm1(fc["fcst"] + fc["series_id"].map(center)), 0, None)
        fc = fc.rename(columns={"series_id": "series", "date": "target_date"})
        fc["origin"] = origin
        rows.append(fc[["origin", "target_date", "series", "hypertree"]])
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions_hypertree{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
