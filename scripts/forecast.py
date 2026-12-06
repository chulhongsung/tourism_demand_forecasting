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
3. The GBDT forecast ('gbdt') is the equal-weight average of the XGBoost and LightGBM results.
4. Chronos-3 (scripts/validate_chronos.py; pretrained, zero-shot, nothing trained here) forecasts the
   0.15 / 0.5 / 0.85 quantiles from the history up to T, with the calendar covariates (Canton Fair on
   the Other series only).
5. Chronos-2, fine-tuned here on the history up to T (full fine-tuning, --chronos2-steps 1000 steps,
   learning rate --chronos2-lr 1e-6, one fit per seed in --chronos2-seeds, quantiles averaged over the
   seeds), forecasts the same quantiles with the same covariates.
6. Final forecast = 1/2 GBDT + 1/4 Chronos-3 median + 1/4 Chronos-2 median (README, "Chronos 검증").
   --no-chronos2 gives 1/2 GBDT + 1/2 Chronos-3 (the previous final), --chronos none the GBDT forecast
   only.

70% prediction interval (README, "구간 예측 (70%)"): the average of four intervals, calibrated with CQR.
a. MQBoost (XGBoost backend, tuned hyperparameters from reports/mqboost_best_params_xgb.json) for the
   0.15 / 0.5 / 0.85 quantiles, without and with Canton features, routed as in step 2. The plain
   MQBoost model gets the same ordered future-calendar features as the point models; the Canton
   model does not.
b. IBUG (tfc.ibug) on each of the four point models: the k = --ibug-k (50) training rows sharing the
   most leaves with the forecast row (100 sampled trees); [q15, q85] = log1p(forecast) -/+ z * sd of
   their training targets. Routed as in step 2, then the XGBoost and LightGBM intervals averaged.
c. Chronos-3 [q15, q85] from step 4 and Chronos-2 [q15, q85] from step 5.
d. Average the four [q15, q85] (before calibration) and calibrate with CQR (tfc.interval): per
   forecast day, shift each end on the log scale by the conformal 85% quantile of past misses. The
   calibration rows are the same average built from saved validation predictions (--calibration
   for MQBoost, --ibug-calibration for IBUG, --chronos-calibration for Chronos-3,
   --chronos2-calibration for Chronos-2, one file per seed; same models, features and routing) with
   target days on or before T, from the last --cal-weeks weeks of origins.
   --no-chronos2 / --chronos none leave the Chronos intervals out, and --ibug-k 0 leaves IBUG out.
e. The interval is widened where needed so it contains the point forecast.

Forecasts cover T+1 .. T+15 for all 20 series (the competition scores days 2-15).

Run from the repository root:
    python -m scripts.forecast [--origin YYYY-MM-DD] [--data PATH] [--out PATH] [--no-interval]
Output (default reports/forecasts/forecast_<T>.csv): one row per series and day with the final
forecast, the 70% interval (lower, upper) and the component forecasts.

The calibration set must reach close to T. For a later origin, extend it first with the MQBoost
validation runs (both, same tags), e.g. for origins up to 2027-01-09:
    python -m scripts.validate_mqboost --model xgb --params reports/mqboost_best_params_xgb.json \
        --cal-window 3 --cal-path --last-origin 2027-01-09 --folds 60 --tag mq_xgb_winpath_prevhp
    (and the same with --canton --canton-scope other --tag mq_xgb_canton_other_tuned)
and the IBUG runs (four, tags ibug_xgb, ibug_xgb_canton_other, ibug_lgbm, ibug_lgbm_canton_other):
    python -m scripts.validate_xgb --model xgb --cal-window 3 --cal-path --ibug 50,200,1000 \
        --last-origin 2027-01-09 --folds 60 --tag ibug_xgb
    (--model lgbm for LightGBM; --canton --canton-scope other instead of --cal-window 3 --cal-path)
and the Chronos runs:
    python -m scripts.validate_chronos --model chronos-3 --covariates calendar --last-origin 2027-01-09 \
        --folds 60 --tag chronos3_cov
    python -m scripts.validate_chronos --model chronos-2 --covariates calendar --finetune-steps 1000 \
        --finetune-mode full --finetune-lr 1e-6 --seed 42 --last-origin 2027-01-09 --folds 60 \
        --tag chronos2_ft_full6      (and the other seeds of --chronos2-seeds, tags ..._seed<N>)
The Chronos models run on the GPU if there is one. Each Chronos-2 fine-tuning takes about 150 s on an
RTX 5090 (25 GB of GPU memory); on a CPU it is much slower.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import scripts.validate_xgb as vx
from tfc.calendar import canton_calendar
from tfc.data import DATA_PATH, load_wide
from tfc.features import build_panel
from tfc.ibug import IBUG
from tfc.interval import ALPHA, MIN_CAL, apply_shifts, cqr_shifts
from tfc.seed import set_seed

ROUTED = ["Express Rail Link West Kowloon | Other", "Shenzhen Bay | Other"]
H = 15
IBUG_TREES = 100  # as in validate_xgb --ibug
Z = float(norm.ppf(1 - ALPHA / 2))
KEY = ["origin", "target_date", "series"]
CHRONOS2_SEEDS = [42]  # fine-tuning seeds of the Chronos-2 forecast (validate_chronos --seed)


def torch_default_kernels() -> None:
    """Undo set_seed's deterministic PyTorch kernels: the Chronos validation runs (validate_chronos) use
    PyTorch's defaults, and the fine-tuned Chronos-2 only matches them exactly with the same kernels.
    The GBDT, MQBoost and IBUG parts do not use PyTorch."""
    try:
        import torch
    except ImportError:
        return
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":  # set by set_seed, before any CUDA call
        del os.environ["CUBLAS_WORKSPACE_CONFIG"]
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False


def chronos2_calibration_paths(seeds):
    """Validation predictions of the fine-tuned Chronos-2, one file per seed (seed 42: no suffix)."""
    return [f"reports/validation_predictions_chronos2_ft_full6{'' if s == 42 else f'_seed{s}'}.csv" for s in seeds]


def fit_predict(panel, features, model, origin, seed, ibug_k=0):
    """Train one model on rows whose target day is <= origin and forecast the origin's 15 days.

    With ibug_k > 0 also return the IBUG 70% interval around the forecast (tfc.ibug, 'normal':
    log1p(forecast) -/+ z * sd of the k nearest training targets), as in scripts/compare_ibug.py."""
    vx.MODEL = model
    vx.FEATURE_LIST = features
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    vx.PARAMS["random_state"] = vx.LGB_PARAMS["random_state"] = seed
    fitted, train = vx.fit(panel, origin, return_train=True)
    test = panel[panel["origin"] == origin].copy()
    if len(test) != 20 * H:
        raise ValueError(f"expected {20 * H} forecast rows at origin {origin.date()}, got {len(test)}")
    test["pred"] = np.clip(np.expm1(test["base"] + fitted.predict(vx.design(test))), 0, None)
    cols = ["pred"]
    if ibug_k:
        st = IBUG(fitted, vx.design(train), train["resid"].values, IBUG_TREES, seed).stats(vx.design(test), [ibug_k])
        c, sd = np.log1p(test["pred"]), st[f"ibug{ibug_k}_sd"]
        test["ibug_q15"], test["ibug_q85"] = np.expm1(c - Z * sd).clip(lower=0), np.expm1(c + Z * sd)
        cols += ["ibug_q15", "ibug_q85"]
    return test.set_index(["target_date", "series"])[cols]


def in_canton_window(dates: pd.Index) -> np.ndarray:
    cf = canton_calendar(dates.min(), dates.max())
    return dates.map(cf["cf_session_day"].notna()).values.astype(bool)


def mq_fit_predict(panel, features, origin, params_path, threads, seed):
    """MQBoost (XGBoost backend, tuned hyperparameters): q15 / q50 / q85 for the origin's 15 days."""
    import scripts.validate_mqboost as vm  # imports mqboost only when the interval is wanted

    vm.MODEL, vm.THREADS, vm.SEED = "xgb", threads, seed
    vm.HP.clear()
    vm.HP.update(vm.DEFAULT_HP)
    vm.HP.update(json.loads(Path(params_path).read_text())["params"])
    vx.FEATURE_LIST = features
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    model = vm.fit(panel, origin)
    test = panel[panel["origin"] == origin].copy()
    q = vm.predict(model, test)
    q.index = pd.MultiIndex.from_frame(test[["target_date", "series"]])
    return q


def read_routed(base_path, canton_path, cols):
    """Saved validation predictions of a plain and a Canton model, routed like the forecast."""
    base, canton = (pd.read_csv(p, parse_dates=["origin", "target_date"]).set_index(KEY).sort_index()
                    for p in (base_path, canton_path))
    sel = in_canton_window(base.index.get_level_values("target_date")) \
        & base.index.get_level_values("series").isin(ROUTED)
    base.loc[sel, cols] = canton[cols].reindex(base.index).loc[sel].values
    return base


def ibug_validation(paths, k):
    """IBUG XGB+LGBM average [q15, q85] ('normal') from saved validate_xgb --ibug predictions."""
    parts = []
    for base_path, canton_path in (paths[:2], paths[2:]):
        p = read_routed(base_path, canton_path, ["log_center", f"ibug{k}_sd"])
        c, sd = p["log_center"], p[f"ibug{k}_sd"]
        parts.append(pd.DataFrame({"q15": np.expm1(c - Z * sd).clip(lower=0), "q85": np.expm1(c + Z * sd)}))
    return (parts[0] + parts[1].reindex(parts[0].index)) / 2


def chronos_validation(paths) -> pd.DataFrame:
    """[q15, q50, q85] of saved validate_chronos predictions, averaged over the files (seeds)."""
    parts = [pd.read_csv(p, parse_dates=["origin", "target_date"]).set_index(KEY).sort_index()[["q15", "q50", "q85"]]
             for p in paths]
    return sum(x.reindex(parts[0].index) for x in parts) / len(parts)


def calibration_shifts(mq_paths, ibug_paths, ibug_k, origin, weeks, chronos_paths=()):
    """CQR shifts per forecast day from saved validation predictions, built like the forecast:
    routed MQBoost [q15, q85], averaged with the IBUG interval when ibug_paths are given and with
    one Chronos interval per entry of chronos_paths (a list of files, averaged: seeds)."""
    cal = read_routed(*mq_paths, ["q15", "q50", "q85"])
    parts = []
    if ibug_paths:
        parts.append(ibug_validation(ibug_paths, ibug_k))
    for paths in chronos_paths:
        parts.append(chronos_validation(paths)[["q15", "q85"]])
    if parts:
        parts = [x.reindex(cal.index) for x in parts]
        keep = np.logical_and.reduce([x["q15"].notna().values for x in parts])
        cal, parts = cal[keep], [x[keep] for x in parts]
        n = 1 + len(parts)
        cal["q15"] = (cal["q15"] + sum(x["q15"] for x in parts)) / n
        cal["q85"] = (cal["q85"] + sum(x["q85"] for x in parts)) / n
    cal = cal.reset_index()
    cal = cal[cal["h"].between(2, 15) & cal["y"].notna() & (cal["target_date"] <= origin)
              & (cal["origin"] > origin - pd.Timedelta(weeks=weeks))]
    if cal.empty:
        raise ValueError(f"no calibration rows with target days on or before {origin.date()}")
    last = cal["target_date"].max()
    if (origin - last).days > 21:
        warnings.warn(f"the calibration set ends {last.date()}, {(origin - last).days} days before the "
                      "origin; extend it with validate_mqboost / validate_xgb --ibug (see the docstring)")
    shifts = cqr_shifts(cal)
    if shifts["s_lo"].isna().any():
        warnings.warn(f"fewer than {MIN_CAL} calibration rows for some forecast days; "
                      "those days use the uncalibrated interval")
    # day 1 is not scored, so it has no calibration rows: use day 2's shift
    shifts.loc[1] = shifts.loc[2]
    return shifts.sort_index(), len(cal), last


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
    ap.add_argument("--no-interval", action="store_true",
                    help="point forecast only (skip MQBoost and IBUG; Chronos-3 still gives its median)")
    ap.add_argument("--ibug-k", type=int, default=50,
                    help="IBUG neighbours; the interval averages MQBoost and IBUG (0 = MQBoost only)")
    ap.add_argument("--ibug-calibration", nargs=4, metavar=("XGB", "XGB_CANTON", "LGBM", "LGBM_CANTON"),
                    default=["reports/validation_predictions_ibug_xgb.csv",
                             "reports/validation_predictions_ibug_xgb_canton_other.csv",
                             "reports/validation_predictions_ibug_lgbm.csv",
                             "reports/validation_predictions_ibug_lgbm_canton_other.csv"],
                    help="validate_xgb --ibug predictions for the CQR calibration")
    ap.add_argument("--chronos", default="chronos-3", choices=["chronos-3", "none"],
                    help="average the GBDT forecast with the Chronos-3 median, and add its interval "
                         "(none = GBDT and MQBoost + IBUG only)")
    ap.add_argument("--chronos-calibration", default="reports/validation_predictions_chronos3_cov.csv",
                    help="validate_chronos --covariates calendar predictions for the CQR calibration")
    ap.add_argument("--no-chronos2", action="store_true",
                    help="leave out the fine-tuned Chronos-2 (final = 1/2 GBDT + 1/2 Chronos-3)")
    ap.add_argument("--chronos2-seeds", type=int, nargs="+", default=CHRONOS2_SEEDS,
                    help="one Chronos-2 fine-tuning per seed; the quantiles are averaged")
    ap.add_argument("--chronos2-steps", type=int, default=1000)
    ap.add_argument("--chronos2-lr", type=float, default=1e-6)
    ap.add_argument("--chronos2-calibration", nargs="+", default=None,
                    help="validate_chronos fine-tuned Chronos-2 predictions for the CQR calibration, one per "
                         "seed (default: reports/validation_predictions_chronos2_ft_full6[_seed<N>].csv)")
    ap.add_argument("--mq-params", default="reports/mqboost_best_params_xgb.json",
                    help="tuned MQBoost (XGBoost) hyperparameters from scripts/tune_mqboost.py")
    ap.add_argument("--calibration", nargs=2, metavar=("BASE_CSV", "CANTON_CSV"),
                    default=["reports/validation_predictions_mq_xgb_winpath_prevhp.csv",
                             "reports/validation_predictions_mq_xgb_canton_other_tuned.csv"],
                    help="MQBoost validation predictions for the CQR calibration (plain, Canton model)")
    ap.add_argument("--cal-weeks", type=int, default=52, help="use calibration origins of the last N weeks")
    ap.add_argument("--threads", type=int, default=4, help="threads for the MQBoost fits")
    args = ap.parse_args()
    for path, target in ((args.xgb_params, vx.PARAMS), (args.lgbm_params, vx.LGB_PARAMS)):
        if path:
            target.clear()
            target.update(json.loads(Path(path).read_text()))
    set_seed(args.seed)
    torch_default_kernels()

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

    ibug_k = 0 if args.no_interval else args.ibug_k
    comp, ibug = {}, {}
    for model in ["xgb", "lgbm"]:
        for name, panel, feats in [(model, plain, f_plain), (f"{model}_canton", canton, f_canton)]:
            r = fit_predict(panel, feats, model, origin, args.seed, ibug_k)
            comp[name] = r["pred"]
            if ibug_k:
                ibug[name] = r[["ibug_q15", "ibug_q85"]]
        print(f"{model}: trained{' (+ IBUG)' if ibug_k else ''}  {time.time() - t0:5.0f}s", flush=True)
    out = pd.DataFrame(comp)

    dates = out.index.get_level_values("target_date")
    routed = in_canton_window(dates) & out.index.get_level_values("series").isin(ROUTED)
    for model in ["xgb", "lgbm"]:
        out[f"{model}_routed"] = np.where(routed, out[f"{model}_canton"], out[model])
    out["gbdt"] = (out["xgb_routed"] + out["lgbm_routed"]) / 2
    out["canton_routed"] = routed.astype(int)
    use_chronos = args.chronos != "none"
    use_chronos2 = use_chronos and not args.no_chronos2
    if use_chronos:
        import torch

        from scripts.validate_chronos import covariate_table, finetune, forecast_quantiles, load_pipeline
        cov = covariate_table(wide.index[0], origin + pd.Timedelta(days=H))
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=H)
        idx = pd.MultiIndex.from_product([days, wide.columns], names=["target_date", "series"])

        def put(prefix, q):  # q: (series, H, 3)
            for j, name in enumerate(["q15", "q50", "q85"]):
                out[f"{prefix}_{name}"] = pd.Series(q[..., j].T.ravel(), index=idx).reindex(out.index)

        put("chronos", forecast_quantiles(load_pipeline(args.chronos), wide, origin, cov))
        print(f"chronos-3: forecast  {time.time() - t0:5.0f}s", flush=True)
        if use_chronos2:
            base = load_pipeline("chronos-2")
            qs = []
            for seed in args.chronos2_seeds:
                torch.manual_seed(0)
                pipe = finetune(base, wide, origin, cov, args.chronos2_steps, args.chronos2_lr, seed)
                qs.append(forecast_quantiles(pipe, wide, origin, cov))
                print(f"chronos-2: fine-tuned (seed {seed}) and forecast  {time.time() - t0:5.0f}s", flush=True)
            put("chronos2", sum(qs) / len(qs))
            out["forecast"] = out["gbdt"] / 2 + (out["chronos_q50"] + out["chronos2_q50"]) / 4
        else:
            out["forecast"] = (out["gbdt"] + out["chronos_q50"]) / 2
    else:
        out["forecast"] = out["gbdt"]

    interval_cols = []
    if not args.no_interval:
        chronos_cal = ([[args.chronos_calibration]] if use_chronos else []) + \
                      ([args.chronos2_calibration or chronos2_calibration_paths(args.chronos2_seeds)]
                       if use_chronos2 else [])
        shifts, n_cal, cal_last = calibration_shifts(args.calibration, args.ibug_calibration if ibug_k else None,
                                                     ibug_k, origin, args.cal_weeks, chronos_cal)
        # same inputs as the point models (and as the calibration predictions)
        mq_plain = mq_fit_predict(plain, f_plain, origin, args.mq_params, args.threads, args.seed)
        mq_canton = mq_fit_predict(canton, f_canton, origin, args.mq_params, args.threads, args.seed)
        print(f"mqboost: trained  {time.time() - t0:5.0f}s  (calibration: {n_cal} rows, "
              f"target days up to {cal_last.date()})", flush=True)
        for q in ["q15", "q50", "q85"]:
            out[f"mq_{q}"] = np.where(routed, mq_canton[q].reindex(out.index), mq_plain[q].reindex(out.index))
        los, his = [out["mq_q15"]], [out["mq_q85"]]
        if ibug_k:
            # IBUG: per model routed like the point forecast, then the XGB + LGBM average
            for q in ["ibug_q15", "ibug_q85"]:
                out[q] = sum(np.where(routed, ibug[f"{m}_canton"][q].reindex(out.index),
                                      ibug[m][q].reindex(out.index)) for m in ["xgb", "lgbm"]) / 2
            los.append(out["ibug_q15"])
            his.append(out["ibug_q85"])
        for prefix in ["chronos"] * use_chronos + ["chronos2"] * use_chronos2:
            los.append(out[f"{prefix}_q15"])
            his.append(out[f"{prefix}_q85"])
        lo_raw, hi_raw = sum(los) / len(los), sum(his) / len(his)
        h = (out.index.get_level_values("target_date") - origin).days
        s = shifts.reindex(h)
        lo, hi = apply_shifts(lo_raw, hi_raw, s["s_lo"].values, s["s_hi"].values)
        # the point forecast comes from another model: keep it inside the interval
        out["interval_widened"] = ((out["forecast"] < lo) | (out["forecast"] > hi)).astype(int)
        out["lower"] = np.minimum(lo, out["forecast"])
        out["upper"] = np.maximum(hi, out["forecast"])
        out["cqr_shift_lo"], out["cqr_shift_hi"] = s["s_lo"].values, s["s_hi"].values
        interval_cols = ["lower", "upper"]
        extra = ["mq_q15", "mq_q50", "mq_q85", *(["ibug_q15", "ibug_q85"] if ibug_k else []),
                 "cqr_shift_lo", "cqr_shift_hi", "interval_widened"]

    out = out.reset_index()
    out.insert(0, "origin", origin)
    out.insert(2, "h", (out["target_date"] - origin).dt.days)
    out = out.sort_values(["series", "target_date"])
    chronos_cols = [f"{p}_{q}" for p in ["chronos"] * use_chronos + ["chronos2"] * use_chronos2
                    for q in (["q50", "q15", "q85"] if interval_cols else ["q50"])]
    cols = ["origin", "target_date", "h", "series", "forecast", *interval_cols, "gbdt", *chronos_cols, "xgb",
            "lgbm", "xgb_canton", "lgbm_canton", "canton_routed"] + (extra if interval_cols else [])
    path = Path(args.out or f"reports/forecasts/forecast_{origin.date()}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    num = out[cols].select_dtypes("number").columns
    out[cols].round({c: (4 if c.startswith("cqr_shift") else 1) for c in num}).to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows, {int(routed.sum())} routed to the Canton models)")
    if interval_cols:
        print(f"70% interval: {int(out['interval_widened'].sum())} rows widened to contain the point forecast")


if __name__ == "__main__":
    main()
