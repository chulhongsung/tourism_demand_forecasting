"""IBUG: instance-based uncertainty for gradient-boosted trees (Brophy & Lowd, NeurIPS 2022,
arXiv 2205.11412).

For a test row, the affinity of a training row is the number of trees in which both fall into the
same leaf. The k training rows with the highest affinity are the row's neighbours, and the spread
of their training targets gives the uncertainty around the model's own point prediction.

This is a small re-implementation for the XGBoost / LightGBM models of scripts/validate_xgb.py
(the `ibug` package keeps a leaf map of every tree; here a random subset of trees is used, as the
paper suggests for large training sets). The targets are on the model's scale (log residual vs.
the same-weekday baseline), so the neighbour statistics are too.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

QUANTS = (0.15, 0.5, 0.85)


def leaf_matrix(model, x: pd.DataFrame, trees: np.ndarray, chunk: int = 40000) -> np.ndarray:
    """Leaf index of every row in each of the chosen trees (rows x len(trees), int32)."""
    out = np.empty((len(x), len(trees)), dtype=np.int32)
    for s in range(0, len(x), chunk):
        part = x.iloc[s:s + chunk]
        if isinstance(model, xgb.XGBRegressor):
            dm = xgb.DMatrix(part, enable_categorical=True)
            leaves = model.get_booster().predict(dm, pred_leaf=True)
        else:
            leaves = model.booster_.predict(part, pred_leaf=True)
        out[s:s + chunk] = leaves[:, trees]
    return out


class IBUG:
    def __init__(self, model, x_train: pd.DataFrame, y_train: np.ndarray, n_trees: int = 100, seed: int = 0):
        total = model.n_estimators
        rng = np.random.default_rng(seed)
        self.trees = np.sort(rng.choice(total, size=min(n_trees, total), replace=False))
        self.model = model
        self.y = np.asarray(y_train, dtype=np.float64)
        leaves = leaf_matrix(model, x_train, self.trees)
        # per tree: training rows sorted by leaf, to find a leaf's members with searchsorted
        self.order = np.argsort(leaves, axis=0, kind="stable").astype(np.int32)
        self.sorted_leaves = np.take_along_axis(leaves, self.order, axis=0)

    def neighbours(self, x_test: pd.DataFrame, k_max: int, chunk: int = 60) -> np.ndarray:
        """Indices of the k_max highest-affinity training rows per test row, best first."""
        test_leaves = leaf_matrix(self.model, x_test, self.trees)
        n = len(self.y)
        out = np.empty((len(x_test), k_max), dtype=np.int64)
        for s in range(0, len(x_test), chunk):
            tl = test_leaves[s:s + chunk]
            aff = np.zeros((len(tl), n), dtype=np.uint16)
            for j in range(len(self.trees)):
                col = self.sorted_leaves[:, j]
                for leaf in np.unique(tl[:, j]):
                    lo, hi = np.searchsorted(col, leaf, "left"), np.searchsorted(col, leaf, "right")
                    rows = np.flatnonzero(tl[:, j] == leaf)
                    aff[np.ix_(rows, self.order[lo:hi, j])] += 1
            # top k_max by affinity; ties broken by training-row order, so the choice does not depend
            # on the hardware (np.argpartition breaks ties differently on different CPUs)
            for r in range(len(tl)):
                row = aff[r]
                thr = np.partition(row, n - k_max)[n - k_max]  # k_max-th largest affinity
                cand = np.flatnonzero(row >= thr)
                order = np.lexsort((cand, -row[cand].astype(np.int32)))  # affinity desc, then row
                out[s + r] = cand[order[:k_max]]
        return out

    def stats(self, x_test: pd.DataFrame, ks) -> pd.DataFrame:
        """Per test row and k: sd and the 15 / 50 / 85% quantiles of the neighbours' targets."""
        nb = self.neighbours(x_test, max(ks))
        cols = {}
        for k in ks:
            t = self.y[nb[:, :k]]
            cols[f"ibug{k}_sd"] = t.std(axis=1, ddof=1)
            for q, v in zip(QUANTS, np.quantile(t, QUANTS, axis=1)):
                cols[f"ibug{k}_q{int(q * 100)}"] = v
        return pd.DataFrame(cols, index=x_test.index)
