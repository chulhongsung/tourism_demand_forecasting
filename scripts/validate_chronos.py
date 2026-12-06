"""Rolling-origin validation of the Chronos time-series foundation models (Amazon, `chronos-forecasting`)
for point and 70% interval forecasts, with the same origins, scored days and output columns as
scripts/validate_tft.py / validate_mqboost.py.

Zero-shot: the pretrained model reads the history of the 20 series up to the origin T and forecasts
T+1 .. T+15; nothing is trained on this data (Chronos-3 cannot be fine-tuned; --finetune-steps
fine-tunes Chronos-2 on the history up to T). All 20 series go in one batch with cross-learning,
so the model shares information across them.

--covariates calendar adds known-future covariates (their past values and the 15 forecast days),
from the pipeline's calendar (tfc.calendar): weekday (categorical), Mainland day off / legal
holiday / make-up workday / 3+ day block / day in block / block length / days to the next block,
Hong Kong holiday / day off, days from Lunar New Year (0 when far), and the Canton Fair phase and
days to a phase end on the Other series only (neutral on Mainland, as --canton-scope other).

Quantiles 0.15 / 0.5 / 0.85 straight from the model (both models are trained on these levels);
the point forecast is the median.

Run from the repository root (GPU; models download from Hugging Face on first use):
    python -m scripts.validate_chronos --model chronos-3 --covariates calendar --tag chronos3_cov
    python -m scripts.validate_chronos --model chronos-3 --covariates calendar --last-origin 2025-04-26 --folds 23 --tag s2425_chronos3_cov
Outputs reports/validation_predictions_<tag>.csv (q15, q50, q85; 'xgb' = q50) and the validate_xgb
point reports.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.validate_xgb import naive_scales, report
from tfc.calendar import CF_CAP, build_calendar, canton_calendar
from tfc.data import load_wide

H = 15
QUANTILES = [0.15, 0.5, 0.85]
MODELS = {"chronos-3": "amazon/chronos-3", "chronos-2": "amazon/chronos-2", "chronos-bolt": "amazon/chronos-bolt-base"}
CAL = ["cn_off", "cn_legal", "cn_makeup", "cn_long_block", "cn_block_pos", "cn_block_len", "cn_days_to_long",
       "hk_holiday", "hk_off", "cny_rel"]
CANTON = ["cf_phase", "cf_days_to_end"]


def covariate_table(start, end) -> pd.DataFrame:
    cal = build_calendar(start, end)
    cf = canton_calendar(start, end)
    out = cal[CAL].astype(float).copy()
    out["cny_rel"] = out["cny_rel"].fillna(0.0)
    out[CANTON] = cf[CANTON].astype(float)
    out["dow"] = cal["dow"].astype(str)
    return out


def inputs_at(wide: pd.DataFrame, origin: pd.Timestamp, cov: pd.DataFrame | None, context_start=None):
    hist = wide.loc[context_start:origin] if context_start else wide.loc[:origin]
    items = []
    for s in wide.columns:
        target = hist[s].values.astype(np.float32)
        if cov is None:
            items.append(target)
            continue
        past = cov.loc[hist.index]
        fut = cov.loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=H)]
        pc, fc = {}, {}
        for c in cov.columns:
            p, f = past[c].values, fut[c].values
            if c in CANTON and s.endswith("Mainland"):  # Canton Fair on the Other series only
                neutral = 0.0 if c == "cf_phase" else float(CF_CAP)
                p, f = np.full(len(p), neutral), np.full(len(f), neutral)
            if c == "dow":
                pc[c], fc[c] = p.astype(str), f.astype(str)
            else:
                pc[c], fc[c] = p.astype(np.float32), f.astype(np.float32)
        items.append({"target": target, "past_covariates": pc, "future_covariates": fc})
    return items


def load_pipeline(model: str = "chronos-3"):
    """Pretrained pipeline on the GPU if there is one (CPU works, slower)."""
    from chronos import BaseChronosPipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return BaseChronosPipeline.from_pretrained(MODELS[model], device_map=device)


def finetune(pipe, wide: pd.DataFrame, origin: pd.Timestamp, cov: pd.DataFrame | None, steps: int = 1000,
             lr: float = 1e-6, seed: int = 42, mode: str = "full", batch: int = 256, context_start=None,
             output_dir: str = "/tmp/chronos_ft"):
    """Chronos-2 fine-tuned on the history up to the origin (as the validation's --finetune-steps runs)."""
    items = inputs_at(wide, origin, cov, context_start)
    return pipe.fit(items, prediction_length=H, finetune_mode=mode, learning_rate=lr, num_steps=steps,
                    batch_size=batch, output_dir=output_dir, remove_printer_callback=True, seed=seed)


def forecast_quantiles(pipe, wide: pd.DataFrame, origin: pd.Timestamp, cov: pd.DataFrame | None,
                       context_start=None, batch_size: int = 1024, cross_learning: bool = True) -> np.ndarray:
    """q15 / q50 / q85 for T+1 .. T+15 of every series: array (series, H, 3), in wide's column order."""
    items = inputs_at(wide, origin, cov, context_start)
    q, _ = pipe.predict_quantiles(items, prediction_length=H, quantile_levels=QUANTILES,
                                  batch_size=batch_size, cross_learning=cross_learning)
    q = np.stack([x.float().cpu().numpy()[0] for x in q])
    return np.clip(np.sort(q, axis=-1), 0, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-3", choices=list(MODELS))
    ap.add_argument("--covariates", default="none", choices=["none", "calendar"])
    ap.add_argument("--context-start", default=None, help="drop history before this day from the context")
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=1024, help="series per forward pass (targets + covariates)")
    ap.add_argument("--no-cross-learning", action="store_true")
    ap.add_argument("--finetune-steps", type=int, default=0,
                    help="Chronos-2 only: fine-tune on the history up to the origin for this many steps "
                         "(refit every --retrain-every origins; 0 = zero-shot)")
    ap.add_argument("--finetune-mode", default="lora", choices=["lora", "full"])
    ap.add_argument("--finetune-lr", type=float, default=1e-5)
    ap.add_argument("--finetune-batch", type=int, default=256,
                    help="series per fine-tuning batch (targets + covariates, as in Chronos2Pipeline.fit)")
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42,
                    help="fine-tuning seed (transformers TrainingArguments seed; 42 is its default)")
    ap.add_argument("--tag", default="chronos")
    args = ap.parse_args()
    if args.finetune_steps and args.model != "chronos-2":
        raise SystemExit("--finetune-steps needs --model chronos-2")
    suffix = f"_{args.tag}" if args.tag else ""
    torch.manual_seed(0)

    base_pipe = load_pipeline(args.model)
    wide = load_wide()
    cov = covariate_table(wide.index[0], wide.index[-1] + pd.Timedelta(days=H)) if args.covariates == "calendar" else None
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k) for k in range(args.folds)][::-1]
    cal = build_calendar(wide.index[0], wide.index[-1] + pd.Timedelta(days=H))
    rows, pipe, t0 = [], base_pipe, time.time()
    for i, origin in enumerate(origins):
        if args.finetune_steps and i % args.retrain_every == 0:
            pipe = finetune(base_pipe, wide, origin, cov, args.finetune_steps, args.finetune_lr, args.seed,
                            args.finetune_mode, args.finetune_batch, args.context_start,
                            f"/tmp/chronos_ft_{args.tag}")
        q = forecast_quantiles(pipe, wide, origin, cov, args.context_start, args.batch_size,
                               not args.no_cross_learning)        # (S, H, 3)
        S = wide.shape[1]
        h = np.arange(1, H + 1)
        test = pd.DataFrame({"origin": origin, "series": np.repeat(wide.columns, H), "h": np.tile(h, S),
                             "target_date": origin + pd.to_timedelta(np.tile(h, S), unit="D")})
        for j, name in enumerate(["q15", "q50", "q85"]):
            test[name] = q[..., j].ravel()
        test["xgb"] = test["q50"]
        test["y"] = wide.reindex(test["target_date"]).values[np.arange(len(test)), np.repeat(np.arange(S), H)]
        logy = np.log1p(wide.loc[:origin])
        test["median4"] = [np.expm1(np.nanmedian([logy[s].iloc[-1 - ((-hh) % 7) - 7 * k] for k in range(4)]))
                           for hh, s in zip(test["h"], test["series"])]
        last_week = wide.loc[origin - pd.Timedelta(days=6): origin]
        test["snaive"] = [last_week.loc[origin - pd.Timedelta(days=(-hh) % 7), s]
                          for hh, s in zip(test["h"], test["series"])]
        test = test.join(naive_scales(wide, origin), on="series")
        c = cal.reindex(test["target_date"])
        test["cn_long_block"], test["hk_holiday"] = c["cn_long_block"].values, c["hk_holiday"].values
        rows.append(test[["origin", "target_date", "series", "h", "y", "xgb", "q15", "q50", "q85",
                          "median4", "snaive", "scale1", "scale7", "cn_long_block", "hk_holiday"]])
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions{suffix}.csv", index=False)
    report(pred, suffix)


if __name__ == "__main__":
    main()
