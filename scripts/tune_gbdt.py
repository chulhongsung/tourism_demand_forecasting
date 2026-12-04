"""Optuna hyperparameter search for the global XGBoost / LightGBM / CatBoost models of scripts/validate_xgb.py.

Objective: mean MASE (naive-7 scale, days 2-15) over weekly tuning origins, on the validation
protocol (refit every 4 origins, one model per refit). The tuning origins are chosen so that no
target day falls in an evaluation window (December-April of any season, or the round-1 window):
    2024-05-04 .. 2024-11-09 and 2025-05-03 .. 2025-11-08 (28 weekly origins each).
Features are the default set of the recommended pipeline (no optional features).

Reproducibility: TPE sampler seeded (--seed), model random_state fixed (--model-seed), trials run one
at a time, 4 threads. Trial 0 is the current setting (validate_xgb.PARAMS / LGB_PARAMS), so the
search is compared against it. Each refit reports the running mean to a median pruner.
The study is stored in reports/tuning/optuna_<model>.db and can be resumed by running again.

Run from the repository root:
    python -m scripts.tune_gbdt --model xgb --trials 40
    python -m scripts.tune_gbdt --model lgbm --trials 40
    python -m scripts.tune_gbdt --model cat --trials 30
Writes reports/tuning/<model>_trials.csv and reports/tuning/<model>_best_params.json (the full
parameter dict, usable with validate_xgb --params).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

import scripts.validate_xgb as vx
from tfc.data import load_wide
from tfc.features import build_panel

warnings.filterwarnings("ignore", category=RuntimeWarning)
BLOCKS = [("2024-05-04", "2024-11-09"), ("2025-05-03", "2025-11-08")]
RETRAIN_EVERY = 4
FIXED_XGB = dict(objective="reg:absoluteerror", tree_method="hist", enable_categorical=True, n_jobs=4)
FIXED_LGB = dict(objective="l1", subsample_freq=1, min_child_weight=5, n_jobs=4, verbose=-1)
FIXED_CAT = dict(loss_function="MAE", bootstrap_type="Bernoulli", thread_count=4, verbose=0,
                 allow_writing_files=False)


def suggest_cat(trial):
    # one_hot_max_size 2 = CatBoost's CPU default (target statistics / CTRs for the three categorical
    # columns); 32 one-hot encodes all of them, about 3x faster per fit.
    p = dict(
        iterations=trial.suggest_int("iterations", 300, 2000, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        depth=trial.suggest_int("depth", 4, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.1, 30.0, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        rsm=trial.suggest_float("rsm", 0.4, 1.0),
        random_strength=trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        one_hot_max_size=trial.suggest_categorical("one_hot_max_size", [2, 32]),
    )
    return {**FIXED_CAT, **p}


def suggest(trial, model):
    if model == "cat":
        return suggest_cat(trial)
    p = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    )
    if model == "xgb":
        p["max_depth"] = trial.suggest_int("max_depth", 3, 10)
        p["min_child_weight"] = trial.suggest_float("min_child_weight", 1.0, 50.0, log=True)
        return {**FIXED_XGB, **p}
    p["num_leaves"] = trial.suggest_int("num_leaves", 15, 255, log=True)
    p["max_depth"] = trial.suggest_int("max_depth", 4, 12)
    p["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 200, log=True)
    return {**FIXED_LGB, **p}


def current(model):
    """The current setting as a trial dict (search-space keys only; reg terms at library defaults)."""
    if model == "cat":  # the hand-set validate_xgb.CAT_PARAMS
        return dict(iterations=2000, learning_rate=0.08, depth=8, l2_leaf_reg=3.0, subsample=0.7, rsm=1.0,
                    random_strength=1.0, one_hot_max_size=2)
    src = vx.PARAMS if model == "xgb" else vx.LGB_PARAMS
    keys = ["n_estimators", "learning_rate", "subsample", "colsample_bytree", "max_depth"]
    keys += ["min_child_weight"] if model == "xgb" else ["num_leaves", "min_child_samples"]
    p = {k: src[k] for k in keys}
    p["reg_lambda"] = 1.0 if model == "xgb" else 1e-3   # XGBoost default 1, LightGBM default 0
    p["reg_alpha"] = 1e-3                                # both default 0 (lowest value of the range)
    return p


class Problem:
    def __init__(self, model, model_seed):
        self.model, self.model_seed = model, model_seed
        wide = load_wide()
        self.panel = build_panel(wide)
        vx.FEATURE_LIST = vx.feature_list()
        vx.CAT_LEVELS = {c: sorted(self.panel[c].unique()) for c in vx.CATEGORICAL}
        vx.MODEL = model
        self.groups = []  # (fit origin, [(test frame, scale7 per row)] for the origins it serves)
        for a, b in BLOCKS:
            origins = list(pd.date_range(a, b, freq="7D"))
            for i in range(0, len(origins), RETRAIN_EVERY):
                tests = []
                for o in origins[i:i + RETRAIN_EVERY]:
                    t = self.panel[(self.panel["origin"] == o) & self.panel["h"].between(2, 15)
                                   & self.panel["y"].notna()].copy()
                    t = t.join(vx.naive_scales(wide, o)["scale7"], on="series")
                    tests.append(t)
                self.groups.append((origins[i], tests))
        self.n_origins = sum(len(t) for _, t in self.groups)

    def evaluate(self, params, trial=None):
        if self.model == "xgb":
            vx.PARAMS.clear(); vx.PARAMS.update(params, random_state=self.model_seed)
        elif self.model == "cat":
            vx.CAT_PARAMS.clear(); vx.CAT_PARAMS.update(params, random_seed=self.model_seed)
        else:
            vx.LGB_PARAMS.clear(); vx.LGB_PARAMS.update(params, random_state=self.model_seed)
        scores = []
        for step, (fit_origin, tests) in enumerate(self.groups):
            m = vx.fit(self.panel, fit_origin)
            for t in tests:
                pred = np.clip(np.expm1(t["base"] + m.predict(vx.design(t))), 0, None)
                ae = pd.Series(np.abs(pred - t["y"].values), index=t.index)
                scores.append((ae.groupby(t["series"]).mean() / t.groupby("series")["scale7"].first()).mean())
            if trial is not None:
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb", choices=["xgb", "lgbm", "cat"])
    ap.add_argument("--trials", type=int, default=40, help="total trials in the study (resumes up to this)")
    ap.add_argument("--seed", type=int, default=0, help="TPE sampler seed")
    ap.add_argument("--model-seed", type=int, default=0, help="random_state of every model")
    args = ap.parse_args()
    out = Path("reports/tuning")
    out.mkdir(parents=True, exist_ok=True)

    prob = Problem(args.model, args.model_seed)
    print(f"{args.model}: {prob.n_origins} tuning origins, {len(prob.groups)} fits per trial", flush=True)
    study = optuna.create_study(
        study_name=f"{args.model}", storage=f"sqlite:///{out}/optuna_{args.model}.db", load_if_exists=True,
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=3))
    if len(study.trials) == 0:
        study.enqueue_trial(current(args.model), user_attrs={"note": "current setting"})
        if args.model == "cat":
            study.enqueue_trial({**current("cat"), "one_hot_max_size": 32}, user_attrs={"note": "one-hot"})
    t0 = time.time()

    def objective(trial):
        return prob.evaluate(suggest(trial, args.model), trial)

    def log(study, trial):
        print(f"trial {trial.number:3d} {trial.state.name:8s} value={trial.value if trial.value else float('nan'):.4f} "
              f"best={study.best_value:.4f}  {time.time() - t0:6.0f}s", flush=True)

    remaining = args.trials - len([t for t in study.trials if t.state.is_finished()])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[log])

    df = study.trials_dataframe()
    df.to_csv(out / f"{args.model}_trials.csv", index=False)
    fixed = {"xgb": FIXED_XGB, "lgbm": FIXED_LGB, "cat": FIXED_CAT}[args.model]
    best = {**fixed, **study.best_params}
    (out / f"{args.model}_best_params.json").write_text(json.dumps(best, indent=2))
    base = study.trials[0]
    print(f"\ncurrent setting (trial 0): {base.value:.4f}")
    print(f"best (trial {study.best_trial.number}): {study.best_value:.4f}  "
          f"({(study.best_value / base.value - 1) * 100:+.1f}%)")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
