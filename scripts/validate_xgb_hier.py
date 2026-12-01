"""XGBoost + hierarchical reconciliation (control point x origin x transport mode).

The global XGBoost of validate_xgb is trained on the 20 bottom series plus 22 aggregates
(total, 10 control points, 2 origins, 3 transport modes and mode x origin; the air "mode" is
only the Airport, so it is left out as a duplicate), giving 42 base forecasts. They are then
reconciled and the 20 bottom series are scored on the usual protocol (days 2-15).

Covariances for WLS / MinT come from out-of-sample errors of earlier folds whose target dates
are already observed at the origin, so 12 warm-up folds run before the 52 scored ones.

Run from the repository root:  python -m scripts.validate_xgb_hier
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.validate_xgb as vx
from tfc.data import load_wide
from tfc.features import build_panel

MODE = {"Airport": "air", "Express Rail Link West Kowloon": "rail", "Lo Wu": "rail",
        "Lok Ma Chau Spur Line": "rail", "Shenzhen Bay": "road", "Hong Kong-Zhuhai-Macao Bridge": "road",
        "Heung Yuen Wai": "road", "Man Kam To": "road", "Macao Ferry Terminal": "sea",
        "China Ferry Terminal": "sea"}
ORIGINS = ["Mainland", "Other"]


def summing_matrix(bottom):
    cp = [b.split(" | ")[0] for b in bottom]
    org = [b.split(" | ")[1] for b in bottom]
    rows, kind = {}, {}

    def add(name, mask, k):
        rows[name], kind[name] = np.array(mask, float), k

    add("Total | All", [1] * len(bottom), "total")
    for c in sorted(set(cp)):
        add(f"{c} | All", [x == c for x in cp], "cp")
    for o in ORIGINS:
        add(f"All | {o}", [x == o for x in org], "origin")
    for m in ["rail", "road", "sea"]:
        add(f"mode:{m} | All", [MODE[x] == m for x in cp], "mode")
        for o in ORIGINS:
            add(f"mode:{m} | {o}", [MODE[x] == m and y == o for x, y in zip(cp, org)], "mode")
    for i, b in enumerate(bottom):
        add(b, np.eye(len(bottom))[i], "bottom")
    S = pd.DataFrame(rows, index=bottom).T
    return S, pd.Series(kind)


def shrink_cov(E):
    """Schafer-Strimmer shrinkage of the error covariance towards its diagonal."""
    E = E - E.mean(0)
    n = E.shape[0]
    W = E.T @ E / n
    sd = np.sqrt(np.diag(W))
    sd[sd == 0] = 1
    X = E / sd
    R = X.T @ X / n
    V = ((X ** 2).T @ (X ** 2)) / n - R ** 2
    V *= n / (n - 1) ** 2
    off = ~np.eye(len(R), dtype=bool)
    lam = float(np.clip(V[off].sum() / (R[off] ** 2).sum(), 0, 1))
    Rs = R * (1 - lam)
    np.fill_diagonal(Rs, 1)
    return Rs * np.outer(sd, sd), lam


def reconcile(S, F, W):
    """Bottom-level forecasts from base forecasts F (n_series x k) with error covariance W."""
    Wi = np.linalg.pinv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi @ F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-origin", default="2026-11-14")
    ap.add_argument("--folds", type=int, default=52)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--error-window", type=int, default=26, help="folds of past errors used for W")
    args = ap.parse_args()

    bottom_wide = load_wide()
    bottom = list(bottom_wide.columns)
    S, kind = summing_matrix(bottom)
    agg = pd.DataFrame(bottom_wide.values @ S.values.T, index=bottom_wide.index, columns=S.index)
    panel = build_panel(agg)
    vx.CAT_LEVELS = {c: sorted(panel[c].unique()) for c in vx.CATEGORICAL}

    n_all = args.folds + args.warmup
    origins = [pd.Timestamp(args.last_origin) - pd.Timedelta(days=args.step * k) for k in range(n_all)][::-1]
    names = list(S.index)
    sub33 = [n for n in names if kind[n] != "mode"]
    S42, S33 = S.values, S.loc[sub33].values

    base_rows, out, model, t0 = [], [], None, time.time()
    for i, origin in enumerate(origins):
        if model is None or i % args.retrain_every == 0:
            model = vx.fit(panel, origin)
        test = panel[panel["origin"] == origin].copy()
        test["base"] = np.clip(np.expm1(test["base"] + model.predict(vx.design(test))), 0, None)
        F = test.pivot(index="series", columns="h", values="base").loc[names]
        Y = test.pivot(index="series", columns="h", values="y").loc[names]
        base_rows.append((origin, F, Y))

        if i >= args.warmup:
            # past out-of-sample errors whose targets are observed by this origin
            errs = []
            for o, Fp, Yp in base_rows[-args.error_window - 1:-1]:
                seen = [h for h in Fp.columns if o + pd.Timedelta(days=int(h)) <= origin]
                if seen:
                    errs.append((Yp[seen] - Fp[seen]).T.values)
            E = np.vstack(errs)
            E = E[~np.isnan(E).any(1)]
            W_mint, lam = shrink_cov(E)
            W_var = np.diag(np.diag(W_mint))
            fc = {"xgb42_base": F.loc[bottom].values}
            fc["ols"] = reconcile(S42, F.values, np.eye(len(names)))
            fc["wls_struct"] = reconcile(S42, F.values, np.diag(S42.sum(1)))
            fc["wls_var"] = reconcile(S42, F.values, W_var)
            fc["mint_shrink"] = reconcile(S42, F.values, W_mint)
            idx33 = [names.index(n) for n in sub33]
            fc["mint_shrink_33"] = reconcile(S33, F.loc[sub33].values, W_mint[np.ix_(idx33, idx33)])
            for m, b in fc.items():
                df = pd.DataFrame(np.clip(b, 0, None), index=bottom, columns=F.columns).stack()
                df = df.rename(m).reset_index()
                df.columns = ["series", "h", m]
                out.append(df.assign(origin=origin, method=m).rename(columns={m: "pred"}))
            # aggregate-level accuracy of base vs MinT (for the report)
        print(f"fold {i + 1:2d}/{n_all} origin {origin.date()}  {time.time() - t0:5.0f}s", flush=True)

    pred = pd.concat(out, ignore_index=True)
    pred = pred.pivot_table(index=["origin", "series", "h"], columns="method", values="pred").reset_index()
    Path("reports").mkdir(exist_ok=True)
    pred.to_csv("reports/validation_predictions_xgb_hier.csv", index=False)


if __name__ == "__main__":
    main()
