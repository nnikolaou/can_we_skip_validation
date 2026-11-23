"""Extension 1: cheap measures and shortlist cascades versus multi-fidelity hyperparameter search.

For every candidate the fidelity runs record a timed learning curve on a fixed 80/20 split
(training fractions 1/16 ... 1 of the 80%), the full-data training time and cheap statistics.
We simulate, per task:
  CV5            5-fold CV on all candidates                       cost = sum 5 * t(80%)
  HO20           single 20% hold-out on all candidates             cost = sum t(80%)
  SH-eta2/eta3   successive halving on hold-out error over data-fraction rungs (core of Hyperband/BOHB)
  SH from 1/4    successive halving starting at the 1/4 rung
  LC-extrap      fit a + b m^-c to the first three rungs of every candidate, pick the best extrapolation
  train_err      training error of full-data fits                  cost = sum t(full) + statistics
  rule           3-feature depth-3 tree (train err, margin, flip rate), trained leave-one-dataset-out
  rule->HO20(k)  shortlist k by the rule, then hold-out among them
  rule->CV5(k)   shortlist k by the rule, then 5-fold CV among them (CV error from the main runs)
Cost is expressed relative to CV5 on the same task; regret in test-error points.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.tree import DecisionTreeRegressor

A = "analysis"
FR = [0.0625, 0.125, 0.25, 0.5, 1.0]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).fillna(0.5).values


def data():
    fid = load("results_fidelity")
    main = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    keep = ["dataset", "family", "config_id", "cv_err", "train_err", "neg_margin_mean", "flip_rate_s03"]
    m = main[keep].rename(columns={c: c + "_main" for c in keep[3:]})
    df = fid.merge(m, on=["dataset", "family", "config_id"], how="inner")
    return df


def sh(errs, costs, m_idx, rungs, eta):
    """errs/costs: dict rung -> array over candidates. Returns (selected index, total cost)."""
    alive = list(m_idx); cost = 0.0
    for j, r in enumerate(rungs):
        e = errs[r][alive]; cost += costs[r][alive].sum()
        if j == len(rungs) - 1 or len(alive) == 1:
            return alive[int(np.nanargmin(np.where(np.isnan(e), np.inf, e)))], cost
        keep = max(1, int(np.ceil(len(alive) / eta)))
        order = np.argsort(np.where(np.isnan(e), np.inf, e), kind="stable")[:keep]
        alive = [alive[i] for i in order]
    return alive[0], cost


def lc_pick(errs, sizes, rungs_fit, target):
    preds = []
    for i in range(len(errs[rungs_fit[0]])):
        x = np.array([sizes[r][i] for r in rungs_fit], float); y = np.array([errs[r][i] for r in rungs_fit], float)
        try:
            p, _ = curve_fit(lambda m, a, b, c: a + b * m ** (-c), x, y, p0=[y[-1] * 0.8, 1, 0.5],
                             bounds=([0, 0, 0.01], [1, 100, 3]), maxfev=3000)
            preds.append(p[0] + p[1] * target[i] ** (-p[2]))
        except Exception:
            preds.append(y[-1])
    return int(np.argmin(preds))


def rule_scores(df, pool_col):
    """Leave-one-dataset-out 3-feature tree; returns score per row."""
    feats = ["train_err_main", "neg_margin_mean_main", "flip_rate_s03_main"]
    X = np.zeros((len(df), 3)); y = np.zeros(len(df))
    for _, idx in df.groupby(pool_col).groups.items():
        g = df.loc[idx]
        X[df.index.get_indexer(idx)] = np.column_stack([rk(g[f]) for f in feats]); y[df.index.get_indexer(idx)] = rk(g.test_err)
    s = np.zeros(len(df))
    for d in df.dataset.unique():
        tr = (df.dataset != d).values
        m = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(X[tr], y[tr])
        s[~tr] = m.predict(X[~tr])
    return s


def simulate(df, pool_col, label):
    df = df.reset_index(drop=True)
    df["rule"] = rule_scores(df, pool_col)
    rows = []
    for task, g in df.groupby(pool_col):
        g = g.reset_index(drop=True); m = len(g)
        if m < 6 or g.test_err.std() == 0:
            continue
        T = g.test_err.values; best = T.min()
        errs = {r: g[f"lc_err_{r:.4f}"].values for r in FR}; costs = {r: g[f"lc_t_{r:.4f}"].fillna(0).values for r in FR}
        sizes = {r: g[f"lc_n_{r:.4f}"].values for r in FR}
        cv_cost = 5 * costs[1.0].sum()
        cheap_cost = (g.t_train + g.t_fit_stats.fillna(0) + g.t_flip_rate.fillna(0)).sum()
        train_all = g.t_train.sum()   # scenario B: candidates already trained on all data (model zoo / checkpoints)
        res = {}
        res["CV5"] = (int(np.nanargmin(g.cv_err_main.values)), cv_cost)
        res["HO20"] = (int(np.nanargmin(np.where(np.isnan(errs[1.0]), np.inf, errs[1.0]))), costs[1.0].sum())
        res["SH eta=2"] = sh(errs, costs, range(m), FR, 2)
        res["SH eta=3"] = sh(errs, costs, range(m), [0.0625, 0.25, 1.0], 3)
        res["SH eta=2 from 1/4"] = sh(errs, costs, range(m), [0.25, 0.5, 1.0], 2)
        res["LC extrapolation"] = (lc_pick(errs, sizes, [0.0625, 0.125, 0.25], sizes[1.0]),
                                   sum(costs[r].sum() for r in [0.0625, 0.125, 0.25]))
        res["train_err"] = (int(np.argmin(g.train_err_main.values + 1e-9 * np.arange(m))), cheap_cost)
        res["rule"] = (int(np.argmin(g.rule.values)), cheap_cost)
        order = np.argsort(g.rule.values, kind="stable")
        for k in (2, 3, 5, 8):
            if k >= m:
                continue
            sl = order[:k]
            res[f"rule -> HO20 (k={k})"] = (sl[int(np.nanargmin(np.where(np.isnan(errs[1.0][sl]), np.inf, errs[1.0][sl])))],
                                             cheap_cost + costs[1.0][sl].sum())
            res[f"rule -> CV5 (k={k})"] = (sl[int(np.nanargmin(g.cv_err_main.values[sl]))], cheap_cost + 5 * costs[1.0][sl].sum())
            res[f"rule -> SH (k={k})"] = sh(errs, costs, list(sl), [0.25, 0.5, 1.0], 2)
            res[f"rule -> SH (k={k})"] = (res[f"rule -> SH (k={k})"][0], res[f"rule -> SH (k={k})"][1] + cheap_cost)
        uses_measures = lambda nm: nm.startswith("rule") or nm == "train_err"
        for name, (i, c) in res.items():
            cB = c - train_all if uses_measures(name) else c
            rows.append(dict(setting=label, task=task, method=name, regret=100 * (T[i] - best), cost_rel=c / cv_cost,
                             cost_rel_pretrained=cB / cv_cost, m=m))
    return pd.DataFrame(rows)


def main():
    df = data()
    df["task_wf"] = df.dataset + "/" + df.family
    df["task_x"] = df.dataset + "/ALL"
    within = simulate(df, "task_wf", "within-family")
    cross = simulate(df, "task_x", "cross-family")
    r = pd.concat([within, cross]); r.to_csv(f"{A}/fidelity_tasks.csv", index=False)
    s = r.groupby(["setting", "method"]).agg(regret=("regret", "mean"), regret_median=("regret", "median"),
                                             cost_rel=("cost_rel", "median"), cost_rel_pretrained=("cost_rel_pretrained", "median"),
                                             n=("regret", "size")).reset_index()
    s.to_csv(f"{A}/fidelity_summary.csv", index=False)
    print(s.round(3).to_string())
    return s


if __name__ == "__main__":
    main()
