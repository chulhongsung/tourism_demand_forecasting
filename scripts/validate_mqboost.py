"""Rolling-origin validation of a multi-quantile GBDT (MQBoost) for point and interval forecasts.

MQBoost (https://github.com/RektPunk/MQBoost) fits one GBDT for several quantile levels at once:
the training rows are stacked once per level with the level as an extra feature '_tau', the
pinball (check) loss is used, and a monotone constraint on '_tau' keeps the quantiles from
crossing. Backend is XGBoost or LightGBM.

Everything else is as in scripts/validate_xgb.py: same panel and features, target
log1p(y) - base (base = median of the last 4 same weekdays), closures out of training, weekly
origins, refit every 4 origins, days 2-15 scored.

Quantile levels: 0.15, 0.5, 0.85. The point forecast is the median (q50); the interval is the
central 70% interval [q15, q85] (README, "구간 예측"). Quantiles are equivariant under the
monotone map y = expm1(base + r), so the quantiles of the residual give quantiles of y.

Run from the repository root:
    python -m scripts.validate_mqboost --model xgb --tag mq_xgb
    python -m scripts.validate_mqboost --model xgb --params reports/mqboost_best_params_xgb.json --tag mq_xgb_tuned
--params takes the tuned hyperparameters written by scripts/tune_mqboost.py.
Outputs reports/validation_predictions_<tag>.csv with columns q15, q50, q85, and 'xgb' (= q50,
so the point-forecast comparison scripts work unchanged).
"""
import argparse
import functools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from mqboost import MQDataset, MQRegressor
from mqboost.base import FUNC_TYPE, ModelName, TypeName

import scripts.validate_xgb as vx
from tfc.data import load_wide
from tfc.features import build_panel
from tfc.metrics import interval_report

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# MQDataset builds xgb.DMatrix without enable_categorical; the panel has categorical columns.
for _t in (TypeName.train_dtype, TypeName.predict_dtype):
    FUNC_TYPE[ModelName.xgboost][_t] = functools.partial(xgb.DMatrix, enable_categorical=True)

ALPHAS = [0.15, 0.5, 0.85]
MODEL = "xgb"
SEED = 0
THREADS = 4
# Default hyperparameters: the validate_xgb setting. Tuned values (scripts/tune_mqboost.py) override them.
DEFAULT_HP = dict(learning_rate=0.05, rounds=600, max_depth=6, num_leaves=63, min_rows=5,
                  min_data_in_leaf=20, subsample=0.8, colsample=0.8, lambda_rows=1.0)
HP = dict(DEFAULT_HP)


def mq_params(n_rows: int) -> dict:
    """Tree settings. MQBoost divides gradients and hessians by the number of training rows, so a
    hessian-based minimum leaf size of k rows is k / n, and the L2 penalty is scaled the same way
    (lambda = lambda_rows rows) so it does not swamp the normalised hessians."""
    hp = HP
    min_hess = hp["min_rows"] / n_rows
    if MODEL == "xgb":
        return dict(tree_method="hist", learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
                    min_child_weight=min_hess, reg_lambda=hp["lambda_rows"] / n_rows,
                    subsample=hp["subsample"], colsample_bytree=hp["colsample"], base_score=0.0,
                    nthread=THREADS, seed=SEED)
    return dict(learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], num_leaves=hp["num_leaves"],
                min_sum_hessian_in_leaf=min_hess, lambda_l2=hp["lambda_rows"] / n_rows,
                min_data_in_leaf=hp["min_data_in_leaf"], bagging_fraction=hp["subsample"], bagging_freq=1,
                feature_fraction=hp["colsample"], num_threads=THREADS, seed=SEED, verbose=-1)


def backend() -> str:
    return "xgboost" if MODEL == "xgb" else "lightgbm"


def fit(panel: pd.DataFrame, origin: pd.Timestamp) -> MQRegressor:
    train = panel[(panel["target_date"] <= origin) & panel["y"].notna()]
    closure = (train["y"] == 0) & (np.expm1(train["level"]) > 20)
    train = train[~closure]
    data = MQDataset(alphas=ALPHAS, data=vx.design(train), label=train["resid"].values, model=backend())
    model = MQRegressor(params=mq_params(len(train)), model=backend(), objective="check")
    model.fit(data, num_boost_round=HP["rounds"])
    return model


def predict(model: MQRegressor, test: pd.DataFrame) -> pd.DataFrame:
    """Quantile forecasts on the original scale, one column per level (q15, q50, q85)."""
    q = model.predict(MQDataset(alphas=ALPHAS, data=vx.design(test), model=backend()))
    q = np.sort(q, axis=0)  # monotone constraint already prevents crossing; this is a guard
    out = np.clip(np.expm1(test["base"].values[None, :] + q), 0, None)
    return pd.DataFrame({f"q{round(a * 100)}": out[i] for i, a in enumerate(ALPHAS)}, index=test.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgb", choices=["xgb", "lgbm"], help="MQBoost backend")
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--canton", action="store_true")
    ap.add_argument("--cal-window", type=int, default=0,
                    help="ordered future-calendar window of K days around the target day (validate_xgb --cal-window)")
    ap.add_argument("--cal-path", action="store_true",
                    help="origin-to-target / after-target calendar counts (validate_xgb --cal-path)")
    ap.add_argument("--canton-scope", default="all", choices=["all", "other"])
    ap.add_argument("--params", default=None, help="JSON file of tuned hyperparameters (tune_mqboost)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    global MODEL, SEED
    MODEL, SEED = args.model, args.seed
    if args.params:
        HP.update(json.loads(Path(args.params).read_text())["params"])
    print("hyperparameters:", HP, flush=True)

    wide = load_wide()
    panel = build_panel(wide, canton=args.canton, cal_window=args.cal_window, cal_path=args.cal_path)
    if args.canton and args.canton_scope == "other":
        panel = vx.canton_other_only(panel)
    vx.FEATURE_LIST = vx.feature_list(canton=args.canton, cal_window=args.cal_window, cal_path=args.cal_path)
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k)
               for k in range(args.folds)][::-1]

    rows, model, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        if model is None or i % args.retrain_every == 0:
            model = fit(panel, origin)
        test = panel[panel["origin"] == origin].copy()
        test = test.join(predict(model, test))
        test["xgb"] = test["q50"]
        test = test.join(vx.naive_scales(wide, origin), on="series")
        rows.append(test[["origin", "target_date", "series", "h", "y", "q15", "q50", "q85", "xgb",
                          "scale1", "scale7", "cn_long_block", "hk_holiday"]])
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions_{args.tag}.csv", index=False)
    print(interval_report(pred[pred["h"].between(2, 15) & pred["y"].notna()]).round(3).to_string())


if __name__ == "__main__":
    main()
