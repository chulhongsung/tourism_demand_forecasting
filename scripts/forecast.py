"""Forecast the next 15 days with the recommended pipeline (see README, "최종 권장 파이프라인").

1. Train four global models on all data up to the origin T (the last observed day by default):
   XGBoost and LightGBM, each without and with Canton Fair features on the Other series
   (validate_xgb --canton --canton-scope other). Same settings as in the validation: the
   Optuna-tuned hyperparameters in validate_xgb.PARAMS / LGB_PARAMS (README, "하이퍼파라미터 튜닝").
   --xgb-params / --lgbm-params replace them with a JSON file, e.g. reports/tuning/xgb_prev_params.json
   for the earlier hand-set values.
   The plain models also get the ordered future-calendar features (validate_xgb --cal-window 3
   --cal-path; README, "순서를 고려한 미래 달력 피처"); the Canton models do not, as in the validation.
   --cal-window 0 / --no-cal-path turn them off.
2. Per model family, take the plain model's forecast, except for XRL West Kowloon | Other and
   Shenzhen Bay | Other on days in a Canton Fair window (7 days before a session to 6 days after
   its last phase), where the Canton model's forecast is used.
3. The final forecast is the equal-weight average of the XGBoost and LightGBM results.

Forecasts cover T+1 .. T+15 for all 20 series (the competition scores days 2-15).

Run from the repository root:
    python -m scripts.forecast [--origin YYYY-MM-DD] [--data PATH] [--out PATH]
Output (default reports/forecasts/forecast_<T>.csv): one row per series and day with the final
forecast and the four component forecasts.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.validate_xgb as vx
from tfc.calendar import canton_calendar
from tfc.data import DATA_PATH, load_wide
from tfc.features import build_panel

ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
H = 15


def fit_predict(panel, features, model, origin, seed):
    """Train one model on rows whose target day is <= origin and forecast the origin's 15 days."""
    vx.MODEL = model
    vx.FEATURE_LIST = features
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    vx.PARAMS["random_state"] = vx.LGB_PARAMS["random_state"] = seed
    fitted = vx.fit(panel, origin)
    test = panel[panel["origin"] == origin].copy()
    if len(test) != 20 * H:
        raise ValueError(f"expected {20 * H} forecast rows at origin {origin.date()}, got {len(test)}")
    test["pred"] = np.clip(np.expm1(test["base"] + fitted.predict(vx.design(test))), 0, None)
    return test.set_index(["target_date", "series"])["pred"]


def in_canton_window(dates: pd.Index) -> np.ndarray:
    cf = canton_calendar(dates.min(), dates.max())
    return dates.map(cf["cf_session_day"].notna()).values.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", default=None, help="last observed day used (default: last day in the data)")
    ap.add_argument("--data", default=str(DATA_PATH), help="Excel file in the competition layout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cal-window", type=int, default=3,
                    help="days before / after the target day in the calendar window of the plain models (0 = off)")
    ap.add_argument("--no-cal-path", action="store_true",
                    help="leave out the origin-to-target / after-target calendar counts of the plain models")
    ap.add_argument("--xgb-params", default=None, help="JSON file replacing validate_xgb.PARAMS")
    ap.add_argument("--lgbm-params", default=None, help="JSON file replacing validate_xgb.LGB_PARAMS")
    args = ap.parse_args()
    for path, target in ((args.xgb_params, vx.PARAMS), (args.lgbm_params, vx.LGB_PARAMS)):
        if path:
            target.clear()
            target.update(json.loads(Path(path).read_text()))

    wide = load_wide(args.data)
    origin = pd.Timestamp(args.origin) if args.origin else wide.index[-1]
    if origin > wide.index[-1]:
        raise ValueError(f"origin {origin.date()} is after the last observed day {wide.index[-1].date()}")
    wide = wide.loc[:origin]
    if wide.iloc[-28:].isna().any().any():
        raise ValueError("missing values in the last 28 days before the origin; the baseline needs them")

    t0 = time.time()
    cal_path = not args.no_cal_path
    plain = build_panel(wide, cal_window=args.cal_window, cal_path=cal_path)
    canton = vx.canton_other_only(build_panel(wide, canton=True))
    f_plain = vx.feature_list(cal_window=args.cal_window, cal_path=cal_path)
    f_canton = vx.feature_list(canton=True)

    comp = {}
    for model in ["xgb", "lgbm"]:
        comp[f"{model}"] = fit_predict(plain, f_plain, model, origin, args.seed)
        comp[f"{model}_canton"] = fit_predict(canton, f_canton, model, origin, args.seed)
        print(f"{model}: trained  {time.time() - t0:5.0f}s", flush=True)
    out = pd.DataFrame(comp)

    dates = out.index.get_level_values("target_date")
    routed = in_canton_window(dates) & out.index.get_level_values("series").isin(ROUTED)
    for model in ["xgb", "lgbm"]:
        out[f"{model}_routed"] = np.where(routed, out[f"{model}_canton"], out[model])
    out["forecast"] = (out["xgb_routed"] + out["lgbm_routed"]) / 2
    out["canton_routed"] = routed.astype(int)

    out = out.reset_index()
    out.insert(0, "origin", origin)
    out.insert(2, "h", (out["target_date"] - origin).dt.days)
    out = out.sort_values(["series", "target_date"])
    cols = ["origin", "target_date", "h", "series", "forecast", "xgb", "lgbm", "xgb_canton", "lgbm_canton",
            "canton_routed"]
    path = Path(args.out or f"reports/forecasts/forecast_{origin.date()}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    out[cols].round(1).to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows, {int(routed.sum())} routed to the Canton models)")


if __name__ == "__main__":
    main()
