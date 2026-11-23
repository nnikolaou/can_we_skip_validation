"""v6 item 5: measures INSIDE search rather than instead of it.

(a) Model zoo: shortlist the k extractors with the best training-data-only score (LogME, closed-form ridge LOO, or
    the learned combination), then run 5-fold CV of the probe on the shortlist only. Cost relative to CV on all
    extractors, net of feature extraction.
(b) Measure-augmented successive halving on the 40-candidate tasks (results_fidelity2/): at every rung the promotion
    score is either the rung's hold-out error (standard successive halving) or a LightGBM ranker, trained
    leave-one-dataset-out, on the rung's hold-out error AND cheap training-data statistics of the rung models
    (training error, NLL, mean margin, flip rate under input noise on the rung's own training subset). Cost counts
    rung training plus statistics.
"""
import glob, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

A = "analysis"
FR = [0.0625, 0.125, 0.25, 0.5, 1.0]


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).fillna(0.5).values


def zoo_cascade():
    z = pd.read_csv("results_zoo/zoo.csv"); rows = []
    feats = ["neg_logme", "neg_leep", "neg_nce", "neg_hscore", "train_err", "train_nll", "neg_margin_mean", "flip_rate_s03",
             "rand_label_fit", "eff_rank"]
    learned = np.zeros(len(z))
    for t in z.target.unique():           # leave-one-target-out learned score
        tr, te = z[z.target != t], z[z.target == t]
        X = np.vstack([np.column_stack([rk(g[f]) for f in feats]) for _, g in tr.groupby("target")])
        y = np.concatenate([rk(g.test_err) for _, g in tr.groupby("target")])
        m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=10, verbose=-1).fit(X, y)
        learned[(z.target == t).values] = m.predict(np.column_stack([rk(te[f]) for f in feats]))
    z["learned"] = learned
    for t, g in z.groupby("target"):
        g = g.reset_index(drop=True); T = g.test_err.values; best = T.min()
        feat = g.t_fit_stats.values                                  # ~ feature extraction time per extractor
        cv_net = (g.t_cv - feat).clip(lower=0).values; cv_all = cv_net.sum()
        for scorer, tcol in (("LogME", "t_logme"), ("ridge LOO", "t_ridge_loo"), ("learned", None)):
            s = g["neg_logme"].values if scorer == "LogME" else g["ridge_loo"].values if scorer == "ridge LOO" else g.learned.values
            sc_cost = 0.0 if tcol is None else (g[tcol] - feat).clip(lower=0).sum()
            if scorer == "learned":
                sc_cost = sum((g[c] - feat).clip(lower=0).sum() for c in ("t_logme", "t_leep", "t_hscore", "t_flip", "t_rand"))
            order = np.argsort(s, kind="stable")
            for k in (1, 3, 5, 10, 20):
                sl = order[:k]; pick = sl[np.argmin(g.cv_err.values[sl])] if k > 1 else sl[0]
                rows.append(dict(target=t, scorer=scorer, k=k, regret=100 * (T[pick] - best),
                                 cost=(sc_cost + (cv_net[sl].sum() if k > 1 else 0)) / cv_all))
        rows.append(dict(target=t, scorer="CV on all", k=len(g), regret=100 * (T[np.argmin(g.cv_err)] - best), cost=1.0))
    r = pd.DataFrame(rows); s = r.groupby(["scorer", "k"]).agg(regret=("regret", "mean"), cost=("cost", "mean")).reset_index()
    s.to_csv(f"{A}/search_zoo_cascade.csv", index=False); print(s.round(3).to_string())
    return s


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


RUNG_FEATS = ["err", "tr", "margin", "flip", "nll"]


def rung_X(g, f):
    cols = []
    for k in RUNG_FEATS:
        c = f"lc_{k}_{f:.4f}"
        cols.append(rk(g[c]) if c in g and g[c].notna().any() else np.full(len(g), 0.5))
    return np.column_stack(cols)


def sh_run(g, order_fn, rungs, eta, idx, use_stats=True):
    alive = list(idx); cost = 0.0
    for j, f in enumerate(rungs):
        cost += g[f"lc_t_{f:.4f}"].fillna(0).values[alive].sum()
        if use_stats and f != rungs[-1]:
            cost += g.get(f"lc_ts_{f:.4f}", pd.Series(0, index=g.index)).fillna(0).values[alive].sum()
        sc = order_fn(f, alive)
        if j == len(rungs) - 1 or len(alive) == 1:
            return alive[int(np.argmin(sc))], cost
        keep = max(1, int(np.ceil(len(alive) / eta)))
        alive = [alive[i] for i in np.argsort(sc, kind="stable")[:keep]]
    return alive[0], cost


def augmented_sh(R=30):
    df = load("results_fidelity2"); df["task"] = df.dataset + "/" + df.family
    tasks = {t: g.reset_index(drop=True) for t, g in df.groupby("task") if len(g) >= 15 and g.test_err.std() > 0}
    rows = []
    dsets = sorted({t.split("/")[0] for t in tasks})
    for d in dsets:
        train = [g for t, g in tasks.items() if not t.startswith(d + "/")]
        models = {}
        for f in FR[:-1]:     # one ranker per rung, target = within-task rank of test error
            X = np.vstack([rung_X(g, f) for g in train]); y = np.concatenate([rk(g.test_err) for g in train])
            models[f] = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=20, verbose=-1).fit(X, y)
        for t, g in tasks.items():
            if not t.startswith(d + "/"):
                continue
            T = g.test_err.values; best = T.min(); m = len(g)
            cv_cost = 5 * g["lc_t_1.0000"].fillna(0).sum()
            ho = lambda f, alive: np.where(np.isnan(g[f"lc_err_{f:.4f}"].values[alive]), np.inf, g[f"lc_err_{f:.4f}"].values[alive])
            def aug(f, alive):
                if f == 1.0:
                    return ho(f, alive)
                p = models[f].predict(rung_X(g, f))       # ranks within the full candidate set at this rung
                return p[alive]
            def stats_only(f, alive):
                if f == 1.0:
                    return ho(f, alive)
                X = rung_X(g, f); return X[alive, 1] + 0.5 * X[alive, 3]   # training error + flip rate, no learning
            rng = np.random.RandomState(0)
            for r in range(R):
                perm = rng.permutation(m)
                for eta, rungs in ((2, FR), (3, [0.0625, 0.25, 1.0])):
                    for name, fn in (("hold-out error", ho), ("hold-out + rung statistics (learned)", aug),
                                     ("rung training statistics only", stats_only)):
                        i, c = sh_run(g, fn, rungs, eta, perm, use_stats=(name != "hold-out error"))
                        rows.append(dict(task=t, eta=eta, promotion=name, regret=100 * (T[i] - best), cost=c / cv_cost))
    r = pd.DataFrame(rows); r.to_csv(f"{A}/search_aug_sh_runs.csv", index=False)
    s = r.groupby(["eta", "promotion"]).agg(regret=("regret", "mean"), regret_se=("regret", lambda x: x.std() / np.sqrt(len(x))),
                                            cost=("cost", "median"), n=("regret", "size")).reset_index()
    from scipy.stats import wilcoxon
    pt = r.groupby(["task", "eta", "promotion"]).regret.mean().unstack("promotion")
    for eta in (2, 3):
        x = pt.xs(eta, level="eta")
        s.loc[(s.eta == eta) & (s.promotion == "hold-out + rung statistics (learned)"), "p_vs_holdout"] = \
            wilcoxon(x["hold-out + rung statistics (learned)"], x["hold-out error"]).pvalue
    s.to_csv(f"{A}/search_aug_sh.csv", index=False); print(s.round(3).to_string())
    return s


if __name__ == "__main__":
    import sys
    if "zoo" in sys.argv or len(sys.argv) == 1:
        zoo_cascade()
    if "sh" in sys.argv or len(sys.argv) == 1:
        augmented_sh()
