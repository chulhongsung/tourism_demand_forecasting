"""Rolling-origin validation of ETSformer, on the same protocol as scripts/validate_xgb.py.

ETSformer (Woo et al. 2022) is taken unmodified from the official implementation
(third_party/etsformer, https://github.com/salesforce/ETSformer). The model only sees the
past values of a series; it has no input for calendar covariates, so holidays are not known
to it in advance.

Setup: one model for all 20 series, each series a separate univariate sample (enc_in = 1).
Input log1p(y) over the last SEQ_LEN days, normalised by the window mean; output the next 15
days. MAE loss. Closure days are replaced in the input history by the value one week earlier.
Same 52 weekly origins as validate_xgb, refit every 4 folds, score days 2..15.

Run from the repository root:  python -m scripts.validate_etsformer
"""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from third_party.etsformer.model import ETSformer
from tfc.data import load_wide
from tfc.seed import set_seed

H = 15


def clean_closures(wide: pd.DataFrame) -> pd.DataFrame:
    level = wide.rolling(28, min_periods=14).mean().shift(1)
    closure = (wide == 0) & (level > 20)
    out = wide.copy()
    for _ in range(3):
        out = out.mask(closure, out.shift(7))
    return out


def windows(logy: np.ndarray, end: int, seq_len: int, stride: int = 1):
    """(input, target) windows whose target ends at or before row `end` (inclusive), taking every
    `stride`-th window counted back from the latest one."""
    xs, ys = [], []
    for t in range(end - H + 1, seq_len - 1, -stride)[::-1]:
        xs.append(logy[t - seq_len:t])
        ys.append(logy[t:t + H])
    x = np.stack(xs)  # (n, seq_len, n_series)
    y = np.stack(ys)
    x = x.transpose(0, 2, 1).reshape(-1, seq_len)  # one sample per (window, series)
    y = y.transpose(0, 2, 1).reshape(-1, H)
    return x, y


def make_model(args):
    cfg = SimpleNamespace(seq_len=args.seq_len, label_len=0, pred_len=H, enc_in=1, c_out=1,
                          d_model=args.d_model, n_heads=args.n_heads, e_layers=args.layers,
                          d_layers=args.layers, d_ff=args.d_ff, K=args.K, dropout=args.dropout,
                          activation="sigmoid", output_attention=False, std=args.std)
    return ETSformer(cfg)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        mu = x.mean(1, keepdims=True)
        xin = torch.tensor(x - mu, dtype=torch.float32).unsqueeze(-1)
        out = model(xin, None, None, None).squeeze(-1).numpy()
    return out + mu


def train(model, x, y, args):
    mu = x.mean(1, keepdims=True)
    xt = torch.tensor(x - mu, dtype=torch.float32).unsqueeze(-1)
    yt = torch.tensor(y - mu, dtype=torch.float32).unsqueeze(-1)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = len(xt)
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, args.batch):
            b = perm[i:i + args.batch]
            loss = torch.nn.functional.l1_loss(model(xt[b], None, None, None), yt[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--train-start", default="2023-03-01")
    ap.add_argument("--seq-len", type=int, default=112)
    ap.add_argument("--stride", type=int, default=3,
                    help="use every n-th training window (3 is coprime with 7, so all weekdays are covered)")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--K", type=int, default=3, help="top-K Fourier bases")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--std", type=float, default=0.05, help="augmentation noise of the original code")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--origins", default="", help="comma-separated origins (overrides --folds)")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed; the model fitted at fold i uses seed + i (weights, shuffling, dropout)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    set_seed(args.seed)
    torch.set_num_threads(4)

    raw = load_wide().loc[args.train_start:]
    series = list(raw.columns)
    logy = np.log1p(clean_closures(raw).clip(lower=0).values.astype(float))
    dates = raw.index
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k)
               for k in range(args.folds)][::-1]
    if args.origins:
        origins = [pd.Timestamp(o) for o in args.origins.split(",")]

    rows, model, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        end = dates.get_loc(origin)
        if model is None or i % args.retrain_every == 0:
            # Seed before the model is built, so its initial weights depend only on the seed and
            # the fold, not on how many random numbers earlier fits used.
            set_seed(args.seed + i)
            model = make_model(args)
            x, y = windows(logy, end, args.seq_len, args.stride)
            train(model, x, y, args)
        xin = logy[end - args.seq_len + 1:end + 1].T  # (n_series, seq_len)
        fc = np.clip(np.expm1(predict(model, xin)), 0, None)  # (n_series, H)
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
        rows.append(pd.DataFrame({"origin": origin, "target_date": np.tile(days, len(series)),
                                  "series": np.repeat(series, H), "etsformer": fc.reshape(-1)}))
        print(f"fold {i + 1:2d}/{len(origins)} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv(f"reports/validation_predictions_etsformer{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
