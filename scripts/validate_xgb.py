"""Rolling-origin validation of a global gradient-boosted tree model (XGBoost or LightGBM),
mirroring the TFC III rounds. The forecast column in the outputs is called 'xgb' for either
model, so the comparison scripts work unchanged; the run's tag says which model it was.

For each origin T (last observed day) the model is trained only on targets dated <= T, forecasts
T+1..T+15, and is scored on T+2..T+15 (the competition drops the first day).

Run from the repository root:  python -m scripts.validate_xgb
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from tfc.data import load_wide
from tfc.calendar import CANTON_COLS, CF_CAP, HK_BLOCK_COLS, YEAREND_COLS
from tfc.ibug import IBUG
from tfc.features import ANALOG_FEATURES, FEATURES, PATH_COLS, build_panel, fourier_columns, window_columns
from tfc.seed import set_seed

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Hyperparameters from the Optuna search (scripts/tune_gbdt.py, reports/tuning/*_best_params.json).
# The previous hand-set values (600 trees, learning rate 0.05, depth 6, 80% sampling) are in
# reports/tuning/*_prev_params.json; pass one with --params to reproduce the earlier runs.
PARAMS = dict(
    objective="reg:absoluteerror",  # MASE rewards the median, so train on absolute error
    tree_method="hist", n_estimators=1100, learning_rate=0.09334655433248126, max_depth=10,
    min_child_weight=17.751881816455615, subsample=0.5170018802474369, colsample_bytree=0.669971882279743,
    reg_lambda=9.07317388809603, reg_alpha=0.16590359686169992,
    enable_categorical=True, n_jobs=4, random_state=0,
)
LGB_PARAMS = dict(
    objective="l1", n_estimators=1500, learning_rate=0.032985661585383956, max_depth=11, num_leaves=187,
    min_child_weight=5, min_child_samples=121, subsample=0.6479271987680825, subsample_freq=1,
    colsample_bytree=0.7775931252049442, reg_lambda=0.019248989226851903, reg_alpha=2.040941288587876,
    n_jobs=4, random_state=0, verbose=-1,
)
# CatBoost: not tuned. Absolute-error loss like the other two; depth / learning rate set by hand.
CAT_PARAMS = dict(
    loss_function="MAE", iterations=2000, learning_rate=0.08, depth=8, l2_leaf_reg=3.0,
    bootstrap_type="Bernoulli", subsample=0.7, rsm=1.0, border_count=254,
    thread_count=4, random_seed=0, verbose=0, allow_writing_files=False,
)
MODEL = "xgb"
CATEGORICAL = ["series_id", "cn_holiday_code", "dow"]
FEATURE_LIST = list(FEATURES)
SCORED = range(2, 16)


def design(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[FEATURE_LIST].copy()
    if MODEL == "cat":  # CatBoost wants plain string categories
        for c in CATEGORICAL:
            x[c] = x[c].astype(str)
        return x
    for c in CATEGORICAL:
        x[c] = pd.Categorical(x[c], categories=CAT_LEVELS[c])
    return x


def fit(panel: pd.DataFrame, origin: pd.Timestamp, train_start=None, holiday_weight=1.0, return_train=False):
    train = panel[(panel["target_date"] <= origin) & panel["y"].notna()]
    if train_start is not None:  # drop early history (e.g. the 2023 post-reopening recovery)
        train = train[train["origin"] >= pd.Timestamp(train_start)]
    # A zero on a series that normally has traffic is a closure (typhoon etc.): not learnable
    # from the calendar, so keep it out of training. It stays in the evaluation.
    closure = (train["y"] == 0) & (np.expm1(train["level"]) > 20)
    train = train[~closure]
    weight = np.where((train["cn_long_block"] == 1) | (train["hk_holiday"] == 1), holiday_weight, 1.0)
    if MODEL == "cat":
        from catboost import CatBoostRegressor  # optional dependency, only for --model cat
        model = CatBoostRegressor(**CAT_PARAMS, cat_features=CATEGORICAL)
        model.fit(design(train), train["resid"], sample_weight=weight)
        return (model, train) if return_train else model
    model = xgb.XGBRegressor(**PARAMS) if MODEL == "xgb" else lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(design(train), train["resid"], sample_weight=weight)
    return (model, train) if return_train else model


def canton_other_only(panel: pd.DataFrame) -> pd.DataFrame:
    """Give Mainland rows the Canton Fair values of an ordinary day far from any fair.

    Overseas buyers travelling from the fair are counted as 'Other' visitors."""
    mainland = panel["is_mainland"] == 1
    panel.loc[mainland, ["cf_phase", "cf_day"]] = 0
    panel.loc[mainland, ["cf_days_to_end", "cf_days_since_end"]] = CF_CAP
    panel.loc[mainland, "cf_session_day"] = np.nan
    return panel


def feature_list(analog=False, analog_set="all", canton=False, fourier=0, yearend=False,
                 hk_block=False, cal_window=0, cal_path=False) -> list:
    analog_cols = ANALOG_FEATURES if analog_set == "all" else ["hol_key", "hol_uplift_mean"]
    return FEATURES + (analog_cols if analog else []) + (CANTON_COLS if canton else []) \
        + fourier_columns(fourier) + (YEAREND_COLS if yearend else []) \
        + (HK_BLOCK_COLS if hk_block else []) + window_columns(cal_window) \
        + (PATH_COLS if cal_path else [])


def naive_scales(wide: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """In-sample MAE of the one-step and the weekly naive forecast, per series (MASE denominators)."""
    hist = wide.loc[:origin]
    return pd.DataFrame({"scale1": hist.diff(1).abs().mean(), "scale7": hist.diff(7).abs().mean()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7, help="days between origins")
    ap.add_argument("--retrain-every", type=int, default=4, help="refit the model every N folds")
    ap.add_argument("--train-start", default=None, help="ignore training rows with an origin before this date")
    ap.add_argument("--holiday-weight", type=float, default=1.0,
                    help="training weight of rows whose target day is a holiday")
    ap.add_argument("--analog", action="store_true",
                    help="add last year's uplift on the matching holiday day (tfc.features.holiday_analogs)")
    ap.add_argument("--seed", type=int, default=0, help="random_state (row / column subsampling)")
    ap.add_argument("--model", default="xgb", choices=["xgb", "lgbm", "cat"],
                    help="XGBoost, LightGBM or CatBoost")
    ap.add_argument("--fourier", type=int, default=0,
                    help="number of annual and weekly Fourier harmonics of the target day (0 = none)")
    ap.add_argument("--yearend", action="store_true",
                    help="add year-end week features of the target day (tfc.calendar.yearend_calendar)")
    ap.add_argument("--hk-general", action="store_true",
                    help="use all Hong Kong general holidays (adds Good Friday etc.), not only statutory ones")
    ap.add_argument("--hk-block", action="store_true",
                    help="add Hong Kong long-block position / length and Mainland-overlap features "
                         "of the target day (tfc.calendar.HK_BLOCK_COLS)")
    ap.add_argument("--cal-window", type=int, default=0,
                    help="add Mainland day-off / long-block and HK holiday flags of the K days before and "
                         "after the target day, one column per position (tfc.features.window_columns)")
    ap.add_argument("--cal-path", action="store_true",
                    help="add day-off / holiday counts between origin and target and after the target "
                         "within the 15-day window (tfc.features.PATH_COLS)")
    ap.add_argument("--canton", action="store_true",
                    help="add Canton Fair calendar features of the target day (tfc.calendar.canton_calendar)")
    ap.add_argument("--canton-scope", default="all", choices=["all", "other"],
                    help="other: Canton Fair features only on the Other series (neutral values on Mainland rows)")
    ap.add_argument("--analog-set", default="all", choices=["all", "mean"],
                    help="all: key flag, 1y, 2y and mean uplift; mean: key flag and mean uplift only")
    ap.add_argument("--params", default=None,
                    help="JSON file with the model's parameters (e.g. reports/tuning/xgb_best_params.json); "
                         "replaces PARAMS / LGB_PARAMS for the chosen --model, random_state from --seed")
    ap.add_argument("--ibug", default="",
                    help="comma-separated neighbour counts k: add IBUG neighbour statistics (tfc.ibug) "
                         "of the training targets, e.g. 50,200,1000")
    ap.add_argument("--ibug-trees", type=int, default=100, help="trees sampled for the IBUG affinity")
    ap.add_argument("--tag", default="", help="suffix for the output files in reports/")
    args = ap.parse_args()
    if args.params:
        target = {"xgb": PARAMS, "lgbm": LGB_PARAMS, "cat": CAT_PARAMS}[args.model]
        target.clear()
        target.update(json.loads(Path(args.params).read_text()))
    set_seed(args.seed)
    PARAMS["random_state"] = LGB_PARAMS["random_state"] = CAT_PARAMS["random_seed"] = args.seed
    global MODEL
    MODEL = args.model
    suffix = f"_{args.tag}" if args.tag else ""

    wide = load_wide()
    panel = build_panel(wide, analog=args.analog, canton=args.canton, fourier=args.fourier,
                        yearend=args.yearend, hk_general=args.hk_general,
                        hk_block=args.hk_block, cal_window=args.cal_window, cal_path=args.cal_path)
    if args.canton and args.canton_scope == "other":
        panel = canton_other_only(panel)
    global CAT_LEVELS, FEATURE_LIST
    FEATURE_LIST = feature_list(args.analog, args.analog_set, args.canton, args.fourier, args.yearend,
                                args.hk_block, args.cal_window, args.cal_path)
    CAT_LEVELS = {c: sorted(panel[c].unique()) for c in CATEGORICAL}
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k) for k in range(args.folds)][::-1]

    ks = [int(k) for k in args.ibug.split(",")] if args.ibug else []
    if ks and args.model == "cat":
        raise SystemExit("--ibug supports XGBoost and LightGBM only")
    rows, model, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        if model is None or i % args.retrain_every == 0:
            model, train = fit(panel, origin, args.train_start, args.holiday_weight, return_train=True)
            if ks:
                ibug = IBUG(model, design(train), train["resid"].values, args.ibug_trees, args.seed)
        test = panel[panel["origin"] == origin].copy()
        test["xgb"] = np.clip(np.expm1(test["base"] + model.predict(design(test))), 0, None)
        test["median4"] = np.expm1(test["base"])  # median of the last 4 same weekdays
        last_week = wide.loc[origin - pd.Timedelta(days=6): origin]
        test["snaive"] = [last_week.loc[origin - pd.Timedelta(days=(-h) % 7), s]
                          for h, s in zip(test["h"], test["series"])]
        test = test.join(naive_scales(wide, origin), on="series")
        extra = []
        if ks:
            st = ibug.stats(design(test), ks)
            test = test.join(st)
            test["log_center"] = np.log1p(test["xgb"])
            extra = ["log_center", *st.columns]
        rows.append(test[["origin", "target_date", "series", "h", "y", "xgb", "median4", "snaive",
                          "scale1", "scale7", "cn_long_block", "hk_holiday", *extra]])
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions{suffix}.csv", index=False)
    report(pred, suffix)


def report(pred: pd.DataFrame, suffix: str = ""):
    models = ["xgb", "median4", "snaive"]
    scored = pred[pred["h"].isin(SCORED) & pred["y"].notna()].copy()
    for m in models:
        scored[f"ae_{m}"] = (scored[m] - scored["y"]).abs()
    ae = [f"ae_{m}" for m in models]

    def mase(frame, scale):
        # MASE per (origin, series) = mean abs error over the 14 scored days / in-sample naive MAE,
        # then averaged over series and origins.
        g = frame.groupby(["origin", "series"])
        per = g[ae].mean().div(g[scale].first(), axis=0)
        return per

    pd.set_option("display.width", 200)
    per1, per7 = mase(scored, "scale1"), mase(scored, "scale7")
    overall = pd.DataFrame({"MASE (naive-1 scale)": per1.mean(), "MASE (naive-7 scale)": per7.mean(),
                            "MAE": scored[ae].mean(),
                            "WAPE %": scored[ae].sum() / scored["y"].sum() * 100})
    overall.index = models
    print("\n=== Overall, days 2-15, %d origins x 20 series ===" % scored["origin"].nunique())
    print(overall.round(3).to_string())

    by_series = per7.groupby("series").mean()
    by_series.columns = models
    by_series["xgb_vs_snaive_%"] = (by_series["xgb"] / by_series["snaive"] - 1) * 100
    print("\n=== MASE (naive-7 scale) by series ===")
    print(by_series.round(3).to_string())

    by_h = scored.assign(**{m: scored[f"ae_{m}"] / scored["scale7"] for m in models}).groupby("h")[models].mean()
    print("\n=== Scaled abs error (naive-7 scale) by horizon ===")
    print(by_h.round(3).T.to_string())

    by_origin = per7.groupby("origin").mean()
    by_origin.columns = models
    print("\n=== MASE (naive-7 scale) by origin ===")
    print(by_origin.round(3).to_string())
    by_series.round(4).to_csv(f"reports/validation_by_series{suffix}.csv")
    by_origin.round(4).to_csv(f"reports/validation_by_origin{suffix}.csv")
    overall.round(4).to_csv(f"reports/validation_overall{suffix}.csv")


if __name__ == "__main__":
    main()
