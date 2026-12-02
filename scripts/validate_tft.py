"""Rolling-origin validation of a Temporal Fusion Transformer (tfc.tft), on the protocol of
scripts/validate_xgb.py: weekly origins, refit every 4 folds, forecast T+1..T+15, score days 2..15.

One global model for the 20 series. Each sample is (series, last encoder day t):
  static       series id, Mainland/Other, encoder mean and std of log1p(y)
  past         log1p(y) minus the encoder mean, closure-replaced flag, missing flag
  known future calendar of every encoder and decoder day (see --known, --yearend, --canton,
               --hk-general), plus the position relative to the origin
  target       log1p(y[t+1..t+15]) minus the encoder mean; quantile (pinball) loss at
               0.15 / 0.5 / 0.85, the median is the point forecast (MASE rewards the median).
Closures (a zero on a series that normally has traffic) are replaced in the input by the value a
week earlier and left out of the loss; they stay in the evaluation.

Reproducibility: every refit calls tfc.tft.set_seed(seed * 1000 + fold) before the model is built
and the batches are drawn from a generator seeded the same way; deterministic kernels, 4 threads.
Same seed + same environment (requirements-lock.txt) => identical predictions.

Run from the repository root:  python -m scripts.validate_tft [--known holiday] [--tag TAG]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tfc.calendar import build_calendar, canton_calendar, yearend_calendar
from tfc.data import load_wide
from tfc.tft import TFT, quantile_loss, set_seed

H = 15
QUANTILES = (0.15, 0.5, 0.85)
HOLIDAY_REAL = [  # column, divisor
    ("cn_off", 1), ("cn_legal", 1), ("cn_makeup", 1), ("cn_block_len", 10), ("cn_block_pos", 10),
    ("cn_block_rem", 10), ("cn_long_block", 1), ("cn_days_to_long", 30), ("cn_days_since_long", 30),
    ("hk_holiday", 1), ("hk_off", 1), ("hk_days_to_hol", 30), ("hk_days_since_hol", 30),
]


def clean_closures(wide: pd.DataFrame):
    level = wide.rolling(28, min_periods=14).mean().shift(1)
    closure = (wide == 0) & (level > 20)
    out = wide.copy()
    for _ in range(3):
        out = out.mask(closure, out.shift(7))
    return out, closure


def known_features(start, end, args):
    """Calendar inputs per day: (categorical codes, cardinalities, real matrix, real names)."""
    cal = build_calendar(start, end, hk_general=args.hk_general)
    idx = cal.index
    cats = {"dow": (cal["dow"].values, 7), "month": (cal["month"].values - 1, 12)}
    doy = (idx.dayofyear.values - 1) / 365.25
    real = {"dom": cal["dom"].values / 31, "year_sin": np.sin(2 * np.pi * doy),
            "year_cos": np.cos(2 * np.pi * doy)}
    if args.known == "holiday":
        cats["cn_holiday_code"] = (cal["cn_holiday_code"].values, 8)
        for c, div in HOLIDAY_REAL:
            real[c] = cal[c].values / div
        cny = cal["cny_rel"].values
        real["cny_near"] = (~np.isnan(cny)).astype(float)
        real["cny_rel"] = np.nan_to_num(cny / 40)
    if args.yearend:
        ye = yearend_calendar(start, end)
        real["ye_week"] = ye["ye_week"].values
        real["ye_near"] = ye["ye_day"].notna().values.astype(float)
        real["ye_day"] = np.nan_to_num(ye["ye_day"].values / 15)
    if args.canton:
        cf = canton_calendar(start, end)
        cats["cf_phase"] = (cf["cf_phase"].values.astype(int), 4)
        real["cf_day"] = cf["cf_day"].values / 5
        real["cf_days_to_end"] = cf["cf_days_to_end"].values / 15
        real["cf_days_since_end"] = cf["cf_days_since_end"].values / 15
        real["cf_near"] = cf["cf_session_day"].notna().values.astype(float)
        real["cf_session_day"] = np.nan_to_num(cf["cf_session_day"].values / 27)
    cat = np.stack([v for v, _ in cats.values()], 1).astype(np.int64)
    return cat, [c for _, c in cats.values()], np.stack(list(real.values()), 1).astype(np.float32), \
        list(cats) + list(real)


class Data:
    """Arrays over all days (+H calendar days after the last one) and a sample builder."""

    def __init__(self, wide, args):
        self.dates, self.series = wide.index, list(wide.columns)
        clean, closure = clean_closures(wide)
        self.logy_in = np.log1p(clean.clip(lower=0).values).astype(np.float32)  # model input
        self.logy = np.log1p(wide.clip(lower=0).values).astype(np.float32)       # target
        self.closure = closure.values
        self.replaced = (closure & clean.notna()).values.astype(np.float32)
        self.is_mainland = np.array([s.endswith("Mainland") for s in self.series], dtype=np.int64)
        end = self.dates[-1] + pd.Timedelta(days=H)
        self.kcat, self.kcards, self.kreal, self.known_names = known_features(self.dates[0], end, args)
        self.L = args.enc_len

    def batch(self, t, s):
        """Samples with last encoder row t (array) for series s (array)."""
        L = self.L
        enc = t[:, None] + np.arange(-L + 1, 1)[None]          # (B, L)
        dec = t[:, None] + np.arange(1, H + 1)[None]           # (B, H)
        x = self.logy_in[enc, s[:, None]]
        miss = np.isnan(x)
        center = np.nanmean(x, 1)
        std = np.nanstd(x, 1)
        xn = np.nan_to_num(x - center[:, None])
        past = np.stack([xn, self.replaced[enc, s[:, None]], miss.astype(np.float32)], -1)
        days = np.concatenate([enc, dec], 1)
        rel = np.broadcast_to((np.arange(-L + 1, H + 1) / H).astype(np.float32), days.shape)
        known_real = np.concatenate([self.kreal[days], rel[..., None]], -1)
        n = len(self.logy)
        dec_c = np.minimum(dec, n - 1)
        y = self.logy[dec_c, s[:, None]] - center[:, None]
        ok = (dec < n) & ~np.isnan(y) & ~self.closure[dec_c, s[:, None]]
        return dict(
            static_cat=torch.tensor(np.stack([s, self.is_mainland[s]], 1)),
            static_real=torch.tensor(np.stack([center - 8, std * 5], 1).astype(np.float32)),
            past_real=torch.tensor(past.astype(np.float32)),
            known_cat=torch.tensor(self.kcat[days]),
            known_real=torch.tensor(known_real),
        ), torch.tensor(np.nan_to_num(y).astype(np.float32)), torch.tensor(ok.astype(np.float32)), center


def make_model(data, args):
    return TFT(static_cards=[len(data.series), 2], n_static_real=2, n_past_real=3,
               known_cards=data.kcards, n_known_real=data.kreal.shape[1] + 1, enc_len=args.enc_len,
               horizon=H, quantiles=QUANTILES, d=args.hidden, n_heads=args.heads, dropout=args.dropout)


def training_samples(data, end, train_start):
    """All (t, s) whose whole encoder window is observed, from train_start on, whose decoder
    days are on or before row `end` (the origin)."""
    first = max(data.dates.get_loc(pd.Timestamp(train_start)), 0) + data.L - 1
    ts, ss = [], []
    for t in range(first, end - H + 1):
        enc_ok = ~np.isnan(data.logy_in[t - data.L + 1:t + 1]).any(0)
        for s in np.flatnonzero(enc_ok):
            ts.append(t)
            ss.append(s)
    return np.array(ts), np.array(ss)


def train(data, end, args, seed):
    set_seed(seed, args.threads)
    model = make_model(data, args)
    t_all, s_all = training_samples(data, end, args.train_start)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * int(np.ceil(len(t_all) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(len(t_all), generator=gen).numpy()
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            x, y, ok, _ = data.batch(t_all[b], s_all[b])
            loss = quantile_loss(model(**x), y, QUANTILES, ok)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model, len(t_all)


def forecast(model, data, end):
    s = np.arange(len(data.series))
    x, _, _, center = data.batch(np.full(len(s), end), s)
    model.eval()
    with torch.no_grad():
        out, w = model(**x, return_weights=True)
    q = np.clip(np.expm1(out.numpy() + center[:, None, None]), 0, None)  # (S, H, Q)
    return q, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--train-start", default="2023-03-01")
    ap.add_argument("--known", default="holiday", choices=["basic", "holiday"],
                    help="basic: weekday, month, day of month, annual sin/cos only; holiday: + Mainland "
                         "holiday blocks, make-up workdays, HK holidays, Lunar New Year distance")
    ap.add_argument("--yearend", action="store_true", help="add year-end week inputs")
    ap.add_argument("--canton", action="store_true", help="add Canton Fair inputs")
    ap.add_argument("--hk-general", action="store_true", help="all HK general holidays, not only statutory")
    ap.add_argument("--enc-len", type=int, default=56)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--origins", default="", help="comma-separated origins (overrides --folds)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    data = Data(load_wide(), args)
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k) for k in range(args.folds)][::-1]
    if args.origins:
        origins = [pd.Timestamp(o) for o in args.origins.split(",")]
    print(f"known inputs: {data.known_names + ['rel_pos']}", flush=True)

    rows, weights, model, t0 = [], [], None, time.time()
    for i, origin in enumerate(origins):
        end = data.dates.get_loc(origin)
        if model is None or i % args.retrain_every == 0:
            model, n = train(data, end, args, seed=args.seed * 1000 + i)
            print(f"  refit on {n} samples (seed {args.seed * 1000 + i})", flush=True)
        q, w = forecast(model, data, end)
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
        rows.append(pd.DataFrame({
            "origin": origin, "target_date": np.tile(days, len(data.series)),
            "series": np.repeat(data.series, H), "h": np.tile(np.arange(1, H + 1), len(data.series)),
            "tft": q[..., 1].reshape(-1), "tft_q15": q[..., 0].reshape(-1), "tft_q85": q[..., 2].reshape(-1)}))
        weights.append(w["decoder"].mean((0, 1)).numpy())
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions_tft{suffix}.csv", index=False)
    imp = pd.Series(np.mean(weights, 0), index=data.known_names + ["rel_pos"]).sort_values(ascending=False)
    imp.round(4).to_csv(f"reports/tft_decoder_importance{suffix}.csv", header=["weight"])
    Path(f"reports/tft_config{suffix}.json").write_text(json.dumps(
        {**vars(args), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}, indent=2))


if __name__ == "__main__":
    main()
