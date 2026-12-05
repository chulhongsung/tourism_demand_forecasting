"""Rolling-origin validation of a Temporal Fusion Transformer (tfc.tft) for point and 70% interval
forecasts, with the same origins, scored days and output columns as scripts/validate_xgb.py /
validate_mqboost.py (so compare scripts read it the same way).

One global model over the 20 series. Inputs by kind (the TFT treats each kind differently):
- static (per series and origin): series ID, control point, Mainland / Other (categorical);
  log level, log volatility and share of zero days over the last 28 days (real)
- known future (every encoder and decoder day): the target-day calendar of the GBDT pipeline
  (tfc.calendar.build_calendar: weekday, month, Mainland days off / legal holidays / make-up days /
  holiday kind / long-block length, position and remaining days / days to and since a long block,
  Hong Kong holidays and days to / since, Lunar New Year offset), the Canton Fair calendar on the
  Other series only (neutral on Mainland, as --canton-scope other), the same-weekday baseline of
  the day relative to the level, and the position in the window
- observed (encoder only): log1p(arrivals) relative to the level, missing / zero flags
The sequence model sees the order of the days itself, so the ordered window / path features of
the GBDT are not needed.

Target as in the GBDT: log1p(y[T+h]) minus the median of the last four observed same weekdays.
Pinball loss for the 15 / 50 / 85% quantiles; the point forecast is q50, the interval [q15, q85].
Closures (zero on a series that normally has traffic) are left out of the loss, and with
--train-start so are targets before that day.

Training at origin T: windows whose origin is <= T - 1, decoder days after T masked. With --epochs N
the model is trained N epochs with a cosine learning-rate decay. Otherwise the number of epochs is
chosen on a holdout (the last 28 origins whose 15 days are all <= T, trained on windows
ending before them), then the model is refit on all windows with that number of epochs. Refit
every --retrain-every origins; --seeds models averaged quantile by quantile.

Run from the repository root (GPU if available):
    python -m scripts.validate_tft --tag tft
    python -m scripts.validate_tft --last-origin 2025-04-26 --folds 23 --tag s2425_tft
    python -m scripts.validate_tft --last-origin 2024-04-27 --folds 23 --tag s2324_tft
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
from tfc.calendar import CANTON_COLS, CF_CAP, build_calendar, canton_calendar
from tfc.data import load_wide
from tfc.tft import TFT, quantile_loss

QUANTILES = [0.15, 0.5, 0.85]
H = 15
KNOWN_CAT = ["dow", "month", "cn_holiday_code"]
KNOWN_REAL = ["dom", "doy", "cn_off", "cn_legal", "cn_makeup", "cn_block_len", "cn_block_pos",
              "cn_block_rem", "cn_long_block", "cn_days_to_long", "cn_days_since_long", "hk_holiday",
              "hk_off", "hk_days_to_hol", "hk_days_since_hol", "cny_rel", "cny_near", "special",
              "cf_phase", "cf_day", "cf_days_to_end", "cf_days_since_end", "cf_session_day", "cf_near"]
# appended per window: same-weekday baseline relative to the level, position in the window
N_KNOWN_REAL = len(KNOWN_REAL) + 2
N_OBS = 3  # log1p(y) - level, missing, zero


def _shift(a, k):
    out = np.full_like(a, np.nan, dtype=float)
    out[k:] = a[:-k] if k else a
    return out


class Data:
    """Daily arrays for all series, padded with `pad` empty days in front (encoder before the data)."""

    def __init__(self, wide: pd.DataFrame, enc_len: int):
        self.wide, self.L = wide, enc_len
        self.min_target_row = 0  # targets before this row are left out of the loss (--train-start)
        self.dates = wide.index
        n, S = wide.shape
        self.n, self.S = n, S
        pad = self.pad = enc_len
        series = list(wide.columns)
        y = wide.values.astype(float)
        logy = np.log1p(y)
        level = np.log1p(wide.rolling(28, min_periods=14).mean().values)
        std28 = pd.DataFrame(logy).rolling(28, min_periods=14).std().values
        zeros28 = (wide == 0).rolling(28, min_periods=1).sum().values / 28
        base = []
        for r in range(7):  # as tfc.features.build_panel: last four observed same weekdays
            with np.errstate(all="ignore"):
                base.append(np.nanmedian(np.stack([_shift(logy, r + 7 * i) for i in range(4)]), axis=0))
        base = np.stack(base)                                      # (7, n, S)
        # baseline of an encoder day d: median of d-7 .. d-28 (= base[0] at row d-7)
        ref = _shift(base[0], 7)

        # calendar, one row per day from -pad to n + H
        start = self.dates[0] - pd.Timedelta(days=pad)
        end = self.dates[-1] + pd.Timedelta(days=H)
        cal = build_calendar(start, end)
        cf = canton_calendar(start, end)
        cal["cny_near"] = cal["cny_rel"].notna().astype(float)
        cal["cny_rel"] = cal["cny_rel"].fillna(0)
        cal["month"] = cal["month"] - 1
        cf["cf_near"] = cf["cf_session_day"].notna().astype(float)
        cf["cf_session_day"] = cf["cf_session_day"].fillna(0)
        cal = cal.join(cf)
        is_other = np.array([not s.endswith("Mainland") for s in series])
        real = np.repeat(cal[KNOWN_REAL].values.astype(float)[:, None, :], S, axis=1)  # (days, S, F)
        neutral = {"cf_phase": 0, "cf_day": 0, "cf_days_to_end": CF_CAP, "cf_days_since_end": CF_CAP,
                   "cf_session_day": 0, "cf_near": 0}
        for c, v in neutral.items():  # Canton Fair only on the Other series
            real[:, ~is_other, KNOWN_REAL.index(c)] = v
        mu, sd = real.mean(axis=(0, 1)), real.std(axis=(0, 1)) + 1e-6
        self.known_real = (real - mu) / sd
        self.known_cat = np.repeat(cal[KNOWN_CAT].values.astype(np.int64)[:, None, :], S, axis=1)
        self.known_card = [7, 12, 8]

        def padded(a):  # (n, S) -> (pad + n + H, S), NaN outside the data
            out = np.full((pad + n + H, S), np.nan)
            out[pad:pad + n] = a
            return out

        self.logy, self.level, self.ref = padded(logy), padded(level), padded(ref)
        self.std28, self.zeros28 = padded(std28), padded(zeros28)
        self.base = np.stack([padded(b) for b in base])
        cp = pd.Series([s.split(" | ")[0] for s in series]).astype("category").cat.codes.values
        self.static_cat = np.stack([np.arange(S), cp, (~is_other).astype(int)], axis=1)
        self.static_card = [S, int(cp.max()) + 1, 2]

    def pos(self, date) -> int:
        """Row of a date in the padded arrays."""
        return self.pad + self.dates.get_loc(pd.Timestamp(date))

    def windows(self, t: np.ndarray, s: np.ndarray, cutoff: int, level_mu, level_sd):
        """Model inputs and targets for windows with origin rows t, series s. Decoder days after
        `cutoff` (a row) are masked out of the loss."""
        L = self.L
        off = np.arange(-L + 1, H + 1)
        rows = t[:, None] + off[None, :]                           # (B, L+H)
        ss = s[:, None]
        lvl = self.level[t, s][:, None]
        known_real = self.known_real[rows, ss]                     # (B, L+H, F)
        h = np.arange(1, H + 1)
        dec_base = self.base[(-h) % 7][:, t, s].T                  # (B, H): base at the origin
        ref = np.concatenate([self.ref[rows[:, :L], ss], dec_base], axis=1) - lvl
        miss_ref = np.isnan(ref)
        ref = np.nan_to_num(ref)
        posn = np.broadcast_to(off / H, rows.shape)
        known_real = np.concatenate([known_real, ref[..., None], posn[..., None]], axis=-1)
        known_cat = self.known_cat[rows, ss]
        ly = self.logy[rows[:, :L], ss]
        obs = np.stack([np.nan_to_num(ly - lvl), np.isnan(ly) | miss_ref[:, :L],
                        np.nan_to_num(ly, nan=1.0) == 0], axis=-1).astype(float)
        static_real = np.stack([(self.level[t, s] - level_mu) / level_sd, np.nan_to_num(self.std28[t, s]),
                                np.nan_to_num(self.zeros28[t, s])], axis=1)
        target_rows = rows[:, L:]
        yt = self.logy[target_rows, ss]
        target = yt - dec_base
        closure = (yt == 0) & (np.expm1(lvl) > 20)
        mask = ~np.isnan(target) & ~closure & (target_rows <= cutoff) & (target_rows >= self.min_target_row)
        return dict(static_cat=self.static_cat[s], static_real=static_real, known_cat=known_cat,
                    known_real=known_real, observed_real=obs, target=np.nan_to_num(target),
                    mask=mask.astype(float), base=dec_base)

    def origins(self, last: int):
        """All (t, s) with a level, origin row <= last."""
        t, s = np.meshgrid(np.arange(self.pad + 27, last + 1), np.arange(self.S), indexing="ij")
        t, s = t.ravel(), s.ravel()
        ok = ~np.isnan(self.level[t, s]) & ~np.isnan(self.base[:, t, s]).any(axis=0)
        return t[ok], s[ok]


def to_torch(batch, device):
    out = {}
    for k, v in batch.items():
        dtype = torch.long if k in ("static_cat", "known_cat") else torch.float32
        out[k] = torch.as_tensor(np.ascontiguousarray(v), dtype=dtype, device=device)
    return out


def run_epochs(model, opt, data, t, s, cutoff, norm, epochs, batch, device, rng, val=None, sched=None):
    """Train for `epochs` epochs; with val=(t, s, cutoff) return the validation loss per epoch.
    sched: a learning-rate scheduler stepped after every batch."""
    losses = []
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(t))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            b = to_torch(data.windows(t[idx], s[idx], cutoff, *norm), device)
            q, _ = model(b["static_cat"], b["static_real"], b["known_cat"], b["known_real"],
                         b["observed_real"], data.L)
            loss = quantile_loss(q, b["target"], b["mask"], QUANTILES)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            if sched is not None:
                sched.step()
        if val is not None:
            losses.append(evaluate(model, data, *val, norm, device))
    return losses


@torch.no_grad()
def evaluate(model, data, t, s, cutoff, norm, device, batch=2048):
    model.eval()
    tot, cnt = 0.0, 0.0
    for i in range(0, len(t), batch):
        b = to_torch(data.windows(t[i:i + batch], s[i:i + batch], cutoff, *norm), device)
        q, _ = model(b["static_cat"], b["static_real"], b["known_cat"], b["known_real"], b["observed_real"], data.L)
        m = b["mask"].sum().item()
        tot += quantile_loss(q, b["target"], b["mask"], QUANTILES).item() * m
        cnt += m
    return tot / max(cnt, 1)


def new_model(data, args, device):
    return TFT(data.static_card, data.known_card, 3, N_KNOWN_REAL, N_OBS, len(QUANTILES),
               d=args.hidden, heads=args.heads, dropout=args.dropout).to(device)


def fit(data, origin_row, args, device, seed):
    """Choose the number of epochs on the holdout, then refit on everything up to the origin."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t_all, s_all = data.origins(origin_row - 1)
    lv = data.level[t_all, s_all]
    norm = (float(lv.mean()), float(lv.std()))
    if args.epochs:  # fixed number of epochs, cosine learning-rate decay, no holdout
        model = new_model(data, args, device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        steps = args.epochs * -(-len(t_all) // args.batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        run_epochs(model, opt, data, t_all, s_all, origin_row, norm, args.epochs, args.batch, device, rng,
                   sched=sched)
        return model, norm, args.epochs, float("nan")
    v_end = origin_row - H
    v_sel = (t_all > v_end - 28) & (t_all <= v_end)
    tr_sel = t_all <= v_end - 28 - H + 1
    model = new_model(data, args, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses, best, best_ep = [], np.inf, 1
    for ep in range(1, args.max_epochs + 1):
        losses += run_epochs(model, opt, data, t_all[tr_sel], s_all[tr_sel], v_end - 28, norm, 1,
                             args.batch, device, rng, val=(t_all[v_sel], s_all[v_sel], origin_row))
        if losses[-1] < best:
            best, best_ep = losses[-1], ep
        elif ep - best_ep >= args.patience:
            break
    torch.manual_seed(seed)
    model = new_model(data, args, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_epochs(model, opt, data, t_all, s_all, origin_row, norm, best_ep, args.batch, device, rng)
    return model, norm, best_ep, best


@torch.no_grad()
def predict(model, data, origin_row, norm, device):
    model.eval()
    s = np.arange(data.S)
    t = np.full(data.S, origin_row)
    w = data.windows(t, s, origin_row, *norm)
    b = to_torch(w, device)
    q, _ = model(b["static_cat"], b["static_real"], b["known_cat"], b["known_real"], b["observed_real"], data.L)
    return q.cpu().numpy() + w["base"][..., None]                  # (S, H, nq) on the log1p scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--enc-len", type=int, default=56, help="encoder days")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=0,
                    help="train a fixed number of epochs with cosine learning-rate decay instead of "
                         "choosing them on the holdout (0 = holdout)")
    ap.add_argument("--train-start", default=None,
                    help="leave targets dated before this day out of the loss (e.g. 2023-03-01: the "
                         "post-reopening ramp of early 2023); they can still be read by the encoder")
    ap.add_argument("--seeds", type=int, default=1, help="models per fit, quantiles averaged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="tft")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    suffix = f"_{args.tag}" if args.tag else ""

    wide = load_wide()
    data = Data(wide, args.enc_len)
    if args.train_start:
        data.min_target_row = data.pos(args.train_start)
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k) for k in range(args.folds)][::-1]
    cal = build_calendar(wide.index[0], wide.index[-1] + pd.Timedelta(days=H))
    rows, models, t0 = [], None, time.time()
    for i, origin in enumerate(origins):
        o = data.pos(origin)
        if models is None or i % args.retrain_every == 0:
            models = []
            for k in range(args.seeds):
                m, norm, ep, vl = fit(data, o, args, device, args.seed + 1000 * k)
                models.append((m, norm))
                print(f"  fit at {origin.date()} seed {k}: {ep} epochs, holdout loss {vl:.4f}", flush=True)
        q = np.mean([predict(m, data, o, norm, device) for m, norm in models], axis=0)
        q = np.sort(q, axis=-1)
        h = np.arange(1, H + 1)
        test = pd.DataFrame({
            "origin": origin, "series": np.repeat(wide.columns, H), "h": np.tile(h, data.S),
            "target_date": origin + pd.to_timedelta(np.tile(h, data.S), unit="D"),
        })
        for j, name in enumerate(["q15", "q50", "q85"]):
            test[name] = np.clip(np.expm1(q[..., j].ravel()), 0, None)
        test["xgb"] = test["q50"]
        test["median4"] = np.expm1(predict_base(data, o).ravel())
        test["y"] = wide.reindex(test["target_date"]).values[np.arange(len(test)),
                                                             np.repeat(np.arange(data.S), H)]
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


def predict_base(data, origin_row):
    h = np.arange(1, H + 1)
    return data.base[(-h) % 7][:, origin_row, :].T                # (S, H)


if __name__ == "__main__":
    main()
