"""Rolling-origin validation of N-BEATS / N-HiTS, on the same protocol as scripts/validate_xgb.py.

Same 52 weekly origins, refit every 4 folds, forecast T+1..T+15 and score T+2..T+15.
Models are global (one network for all 20 series), trained on log1p(y) with an MAE loss.
NHITS_cal also gets the Mainland / Hong Kong holiday calendar of the target days as future
covariates (N-BEATS in neuralforecast has no covariate input).

Run from the repository root:  python -m scripts.validate_nn
"""
import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from tfc.calendar import build_calendar
from tfc.data import load_wide

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.losses.pytorch import MAE  # noqa: E402
from neuralforecast.models import NBEATS, NHITS  # noqa: E402

H = 15
CAL = ["cn_off", "cn_legal", "cn_makeup", "cn_long_block", "cn_block_pos", "cn_block_rem",
       "hk_holiday", "hk_off", "cn_days_to_long", "cn_days_since_long"]


def calendar_frame(start, end) -> pd.DataFrame:
    cal = build_calendar(start, end)[CAL].astype(float)
    for c in ["cn_block_pos", "cn_block_rem"]:
        cal[c] /= 7
    for c in ["cn_days_to_long", "cn_days_since_long"]:
        cal[c] /= 30
    return cal


def to_long(wide: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    long = wide.stack().rename("y").reset_index()
    long.columns = ["ds", "unique_id", "y"]
    long["y"] = np.log1p(long["y"].clip(lower=0))
    return long.merge(cal, left_on="ds", right_index=True, how="left")


def make_models(steps: int, seed: int):
    common = dict(h=H, input_size=56, loss=MAE(), scaler_type="robust", max_steps=steps,
                  learning_rate=1e-3, batch_size=32, windows_batch_size=256, random_seed=seed,
                  enable_progress_bar=False, enable_model_summary=False, logger=False)
    return [
        NBEATS(alias="nbeats", **common),
        NHITS(alias="nhits", **common),
        NHITS(alias="nhits_cal", futr_exog_list=CAL, **common),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--train-start", default="2023-03-01",
                    help="first day used (every series is open from 2023-02-06)")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    wide = load_wide().loc[args.train_start:]
    cal = calendar_frame(wide.index[0], wide.index[-1] + pd.Timedelta(days=H))
    long = to_long(wide, cal)
    series = list(wide.columns)
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k)
               for k in range(args.folds)][::-1]

    rows, nf, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        hist = long[long["ds"] <= origin]
        if nf is None or i % args.retrain_every == 0:
            nf = NeuralForecast(models=make_models(args.max_steps, args.seed), freq="D")
            nf.fit(df=hist)
        fut_days = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
        futr = pd.DataFrame([(s, d) for s in series for d in fut_days], columns=["unique_id", "ds"])
        futr = futr.merge(cal, left_on="ds", right_index=True, how="left")
        fc = nf.predict(df=hist, futr_df=futr).reset_index()
        fc = fc.rename(columns={"unique_id": "series", "ds": "target_date"})
        for m in ["nbeats", "nhits", "nhits_cal"]:
            fc[m] = np.clip(np.expm1(fc[m]), 0, None)
        fc["origin"] = origin
        rows.append(fc[["origin", "target_date", "series", "nbeats", "nhits", "nhits_cal"]])
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions_nn{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
