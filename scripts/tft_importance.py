"""Variable-selection weights of the TFT: how much weight the model gives each input, by kind.

Fits the TFT once at --origin (same settings as scripts/validate_tft.py) and averages the softmax
weights of its three variable selection networks over the windows of the last --weeks weekly
origins before it: static inputs, encoder inputs (known calendar + observed, past days) and decoder
inputs (known calendar, forecast days). Also the attention weight of each forecast day on the past
days, by lag.

Run from the repository root:
    python -m scripts.tft_importance --origin 2026-11-14 --train-start 2023-03-01
Writes reports/tft_importance.csv and prints the tables.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from scripts.validate_tft import H, KNOWN_CAT, KNOWN_REAL, Data, fit, to_torch
from tfc.data import load_wide

STATIC = ["series", "control point", "Mainland / Other", "log level (28d)", "log volatility (28d)",
          "zero-day share (28d)"]
KNOWN = KNOWN_CAT + KNOWN_REAL + ["same-weekday baseline", "position in window"]
OBSERVED = ["log1p(y) - level", "missing", "zero"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", default="2026-11-14")
    ap.add_argument("--weeks", type=int, default=52)
    ap.add_argument("--train-start", default="2023-03-01")
    ap.add_argument("--enc-len", type=int, default=56)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wide = load_wide()
    data = Data(wide, args.enc_len)
    if args.train_start:
        data.min_target_row = data.pos(args.train_start)
    o = data.pos(args.origin)
    model, norm, ep, _ = fit(data, o, args, device, args.seed)
    print(f"fit at {args.origin}: {ep} epochs")
    rows = np.array([o - 7 * k for k in range(args.weeks)])
    t = np.repeat(rows, data.S)
    s = np.tile(np.arange(data.S), len(rows))
    model.eval()
    with torch.no_grad():
        b = to_torch(data.windows(t, s, o, *norm), device)
        _, w = model(b["static_cat"], b["static_real"], b["known_cat"], b["known_real"], b["observed_real"], data.L)
    res = []
    for kind, names, a in [("static", STATIC, w["static"].mean(0)),
                           ("encoder (past days)", KNOWN + OBSERVED, w["encoder"].mean((0, 1))),
                           ("decoder (forecast days)", KNOWN, w["decoder"].mean((0, 1)))]:
        for n, v in zip(names, a.cpu().numpy()):
            res.append({"kind": kind, "input": n, "weight": float(v)})
    res = pd.DataFrame(res)
    res.to_csv("reports/tft_importance.csv", index=False)
    pd.set_option("display.width", 200)
    for kind, g in res.groupby("kind", sort=False):
        print(f"\n=== {kind} ===")
        print(g.sort_values("weight", ascending=False)[["input", "weight"]].round(3).to_string(index=False))
    # attention of the forecast days on the encoder days, by lag (days before the origin)
    att = w["attention"].mean(0).cpu().numpy()[:, :data.L]            # (H, L)
    lag = pd.Series(att.mean(0)[::-1], index=range(0, data.L), name="attention")
    print("\n=== attention on past days (lag 0 = origin), top 10 ===")
    print(lag.sort_values(ascending=False).head(10).round(4).to_string())


if __name__ == "__main__":
    main()
