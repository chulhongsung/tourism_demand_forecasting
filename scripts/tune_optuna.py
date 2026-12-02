"""Optuna hyper-parameter search for the XGBoost / LightGBM model of validate_xgb.

The objective is the Dec-Apr MASE (7-day naive scale, days 2-15) of the same rolling-origin
validation as validate_xgb, on ONE tuning season (default 2024-25: 23 weekly origins up to
2025-04-26, refit every 4 origins). The other seasons stay out of the search, so their scores
with the best parameters are an honest check.

Trials are stored in an SQLite study, so several workers can run in parallel and a stopped
search can be resumed by running the same command again.

Run from the repository root, e.g.
  python -m scripts.tune_optuna --model xgb --device cuda --trials 40 --study reports/optuna.db
  python -m scripts.tune_optuna --model xgb --best    # print the best parameters as JSON
"""
import argparse
import json
import warnings

import numpy as np
import optuna
import pandas as pd

import scripts.validate_xgb as vx
from tfc.data import load_wide
from tfc.features import build_panel

warnings.filterwarnings("ignore")


def suggest(trial: optuna.Trial, model: str) -> dict:
    common = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    )
    if model == "xgb":
        common.update(
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        )
    else:
        common.update(
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            max_depth=trial.suggest_int("max_depth", 4, 12),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 300, log=True),
        )
    return common


def apply_params(model: str, params: dict, device: str = "cpu", n_jobs: int = 4):
    """Write params into validate_xgb's parameter dicts (fixed parts: objective, seed, etc.)."""
    if model == "xgb":
        vx.PARAMS.update(params, n_jobs=n_jobs)
        if device == "cuda":
            vx.PARAMS["device"] = "cuda"
    else:
        vx.LGB_PARAMS.update(params, n_jobs=n_jobs)


def season_mase(panel, wide, origins, retrain_every, report=None):
    """Dec-Apr MASE over the origins; report(step, running value) after each refit block."""
    rows, model = [], None
    for i, origin in enumerate(origins):
        if model is None or i % retrain_every == 0:
            if rows and report is not None:
                report(i // retrain_every, score(pd.concat(rows)))
            model = vx.fit(panel, origin)
        test = panel[panel["origin"] == origin].copy()
        test["pred"] = np.clip(np.expm1(test["base"] + model.predict(vx.design(test))), 0, None)
        test = test.join(vx.naive_scales(wide, origin), on="series")
        rows.append(test[["origin", "target_date", "series", "h", "y", "pred", "scale7"]])
    return score(pd.concat(rows))


def score(p: pd.DataFrame) -> float:
    p = p[p["h"].between(2, 15) & p["y"].notna() & p["target_date"].dt.month.isin([12, 1, 2, 3, 4])]
    p = p.assign(ae=(p["pred"] - p["y"]).abs())
    g = p.groupby(["origin", "series"])
    return float((g["ae"].mean() / g["scale7"].first()).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb", choices=["xgb", "lgbm"])
    ap.add_argument("--study", default="reports/optuna.db", help="SQLite file of the study")
    ap.add_argument("--trials", type=int, default=40, help="trials for this worker")
    ap.add_argument("--timeout", type=float, default=None, help="seconds for this worker")
    ap.add_argument("--last-origin", default="2025-04-26", help="last origin of the tuning season")
    ap.add_argument("--folds", type=int, default=23)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="XGBoost only")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--best", action="store_true", help="print the best parameters as JSON and exit")
    args = ap.parse_args()

    name = f"{args.model}_{args.last_origin}"
    storage = f"sqlite:///{args.study}"
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=None, n_startup_trials=15),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2),
    )
    if args.best:
        print(json.dumps(study.best_params))
        return
    if not study.trials:  # the current setting as the first trial, so the search starts from it
        cur = vx.PARAMS if args.model == "xgb" else vx.LGB_PARAMS
        study.enqueue_trial({k: cur[k] for k in cur if k in suggest_keys(args.model)} | default_regs(args.model))

    vx.MODEL = args.model
    wide = load_wide()
    panel = build_panel(wide)
    vx.FEATURE_LIST = vx.feature_list()
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=7 * k) for k in range(args.folds)][::-1]
    fixed_xgb, fixed_lgb = dict(vx.PARAMS), dict(vx.LGB_PARAMS)

    def objective(trial):
        vx.PARAMS.clear(); vx.PARAMS.update(fixed_xgb)
        vx.LGB_PARAMS.clear(); vx.LGB_PARAMS.update(fixed_lgb)
        apply_params(args.model, suggest(trial, args.model), args.device, args.n_jobs)

        def report(step, value):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return season_mase(panel, wide, origins, args.retrain_every, report)

    study.optimize(objective, n_trials=args.trials, timeout=args.timeout)


def suggest_keys(model):
    keys = {"n_estimators", "learning_rate", "subsample", "colsample_bytree", "max_depth"}
    return keys | ({"min_child_weight"} if model == "xgb" else {"num_leaves", "min_child_samples"})


def default_regs(model):
    # The libraries' defaults, with 0 mapped to the smallest searched value:
    # XGBoost lambda 1 / alpha 0, LightGBM lambda 0 / alpha 0.
    return {"reg_lambda": 1.0 if model == "xgb" else 1e-3, "reg_alpha": 1e-3}


if __name__ == "__main__":
    main()
