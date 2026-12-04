"""Optuna tuning of the MQBoost hyperparameters (scripts/validate_mqboost.py).

Tuning window: weekly origins between the 2024-25 season and the 2025-26 validation run
(default 2025-05-10 .. 2025-11-01, every 5 weeks = 6 origins). None of these origins is used by any
validation run, so the 2025-26 evaluation is independent of the tuning. (The 2023-24 / 2024-25
evaluations use hyperparameters chosen on later data; only the hyperparameters carry over.)

Objective: mean scaled pinball loss over the three levels 0.15 / 0.5 / 0.85, on days 2-15, each
(origin, series) scaled by the in-sample 7-day naive MAE, as MASE. The 0.5 term is half the MASE
numerator and the 0.15 + 0.85 terms are alpha / 2 times the Winkler score of the 70% interval, so the
objective covers both the point and the interval score. Base model only (no Canton features).

Several worker processes can share one study (journal file storage):
    python -m scripts.tune_mqboost --model xgb --trials 10 --enqueue-default &   # first worker
    python -m scripts.tune_mqboost --model xgb --trials 10 &                     # more workers
Writes reports/mqboost_best_params_<model>.json and reports/mqboost_trials_<model>.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

import scripts.validate_mqboost as vm
import scripts.validate_xgb as vx
from tfc.data import load_wide
from tfc.features import build_panel

LEVELS = np.array([0.15, 0.5, 0.85])


def scaled_pinball(pred: pd.DataFrame) -> float:
    d = pred[pred["h"].between(2, 15) & pred["y"].notna()]
    loss = 0
    for a, col in zip(LEVELS, ["q15", "q50", "q85"]):
        e = d["y"] - d[col]
        loss = loss + np.maximum(a * e, (a - 1) * e)
    d = d.assign(loss=loss / len(LEVELS))
    g = d.groupby(["origin", "series"])
    return float((g["loss"].mean() / g["scale7"].first()).mean())


def suggest(trial: optuna.Trial, model: str) -> dict:
    hp = dict(vm.DEFAULT_HP)
    hp["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
    hp["rounds"] = trial.suggest_int("rounds", 200, 1500, step=100)
    hp["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
    hp["colsample"] = trial.suggest_float("colsample", 0.4, 1.0)
    hp["lambda_rows"] = trial.suggest_float("lambda_rows", 0.1, 100, log=True)
    if model == "xgb":
        hp["max_depth"] = trial.suggest_int("max_depth", 3, 10)
        hp["min_rows"] = trial.suggest_float("min_rows", 1, 500, log=True)
    else:
        hp["max_depth"] = -1
        hp["num_leaves"] = trial.suggest_int("num_leaves", 15, 255, log=True)
        hp["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 10, 1000, log=True)
        hp["min_rows"] = 1e-3
    return hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb", choices=["xgb", "lgbm"])
    ap.add_argument("--trials", type=int, default=15, help="trials run by this process")
    ap.add_argument("--first-origin", default="2025-05-10")
    ap.add_argument("--last-origin", default="2025-11-01")
    ap.add_argument("--step", type=int, default=35)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--storage", default="reports/optuna_mqboost.log")
    ap.add_argument("--enqueue-default", action="store_true", help="also evaluate the default setting")
    ap.add_argument("--enqueue-params", default=None,
                    help="also evaluate this setting first (a reports/mqboost_best_params_<model>.json file)")
    ap.add_argument("--cal-window", type=int, default=0, help="ordered future-calendar window (validate_xgb)")
    ap.add_argument("--cal-path", action="store_true", help="origin-to-target / after-target calendar counts")
    ap.add_argument("--sampler-seed", type=int, default=None, help="TPE sampler seed (None = random)")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for reports/mqboost_best_params_<model><suffix>.json and the trials file")
    args = ap.parse_args()
    vm.MODEL, vm.THREADS = args.model, args.threads

    wide = load_wide()
    panel = build_panel(wide, cal_window=args.cal_window, cal_path=args.cal_path)
    vx.FEATURE_LIST = vx.feature_list(cal_window=args.cal_window, cal_path=args.cal_path)
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    first, last = pd.Timestamp(args.first_origin), pd.Timestamp(args.last_origin)
    origins = list(pd.date_range(first, last, freq=f"{args.step}D"))
    scales = {o: vx.naive_scales(wide, o) for o in origins}

    def objective(trial):
        vm.HP.clear()
        vm.HP.update(suggest(trial, args.model))
        rows, t0 = [], time.time()
        for i, origin in enumerate(origins):  # refit at every origin
            model = vm.fit(panel, origin)
            test = panel[panel["origin"] == origin].copy()
            test = test.join(vm.predict(model, test)).join(scales[origin], on="series")
            rows.append(test[["origin", "series", "h", "y", "q15", "q50", "q85", "scale7"]])
            score = scaled_pinball(pd.concat(rows))
            trial.report(score, i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("seconds", time.time() - t0)
        return score

    storage = JournalStorage(JournalFileBackend(args.storage))
    study = optuna.create_study(study_name=f"mqboost_{args.model}", storage=storage, direction="minimize",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=3))
    if args.enqueue_default:  # the default setting as a trial, for reference (pass to one worker only)
        study.enqueue_trial({k: v for k, v in dict(
            learning_rate=0.05, rounds=600, subsample=0.8, colsample=0.8, lambda_rows=1.0,
            **(dict(max_depth=6, min_rows=5) if args.model == "xgb"
               else dict(num_leaves=63, min_data_in_leaf=20))).items()})
    if args.enqueue_params:  # e.g. the setting tuned without the calendar features, as trial 0
        hp0 = json.loads(Path(args.enqueue_params).read_text())["params"]
        keys = ["learning_rate", "rounds", "subsample", "colsample", "lambda_rows"]
        keys += ["max_depth", "min_rows"] if args.model == "xgb" else ["num_leaves", "min_data_in_leaf"]
        study.enqueue_trial({k: hp0[k] for k in keys}, skip_if_exists=True)
    study.optimize(objective, n_trials=args.trials)

    best = study.best_trial
    hp = dict(vm.DEFAULT_HP)
    vm.HP.clear()
    hp.update(suggest(optuna.trial.FixedTrial(best.params), args.model))
    Path(f"reports/mqboost_best_params_{args.model}{args.out_suffix}.json").write_text(json.dumps(
        {"model": args.model, "objective": "mean scaled pinball (0.15, 0.5, 0.85), days 2-15",
         "tuning_origins": [str(o.date()) for o in origins], "best_value": best.value,
         "cal_window": args.cal_window, "cal_path": args.cal_path,
         "best_trial": best.number, "params": hp}, indent=2))
    study.trials_dataframe().to_csv(f"reports/mqboost_trials_{args.model}{args.out_suffix}.csv", index=False)
    print("best", best.number, best.value, hp)


if __name__ == "__main__":
    main()
