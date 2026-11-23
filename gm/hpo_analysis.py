"""v5 item 5: budget-matched comparison with hyperparameter-search strategies on 40-candidate tasks.

Uses the timed learning curves of results_fidelity_large/ (6 PMLB datasets x 8 families, up to 40 configurations)
and the measures of results_large/. Every strategy is run 50 times per task with random candidate orders; cost is
wall-clock training time relative to 5-fold CV of all candidates. Strategies:
  random search + 20% hold-out (k random candidates, full fidelity), for k = 2..all
  successive halving (eta = 2, 3) and Hyperband (eta = 3, all brackets) on data-fraction rungs 1/16 ... 1
  CV on k random candidates
  3-feature rule (training error, margin, flip rate; tree trained on the original+PMLB tasks of OTHER datasets),
      alone and as a shortlist (top k) for the hold-out; cost with and without training all candidates
Output: analysis/hpo_curves.csv (strategy, budget point, mean regret, mean cost), analysis/hpo_budget.csv (best regret
reachable within a cost budget).
"""
import glob, os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

A = "analysis"
FR = [0.0625, 0.125, 0.25, 0.5, 1.0]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).fillna(0.5).values


def rule_model(exclude):
    df = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    df = df[~df.dataset.isin(exclude)]
    X, y = [], []
    for _, g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        X.append(np.column_stack([rk(g[f]) for f in ("train_err", "neg_margin_mean", "flip_rate_s03")])); y.append(rk(g.test_err))
    return DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(np.vstack(X), np.concatenate(y))


def sh(err, cost, idx, rungs, eta):
    alive = list(idx); c = 0.0
    for j, r in enumerate(rungs):
        e = np.where(np.isnan(err[r][alive]), np.inf, err[r][alive]); c += cost[r][alive].sum()
        if j == len(rungs) - 1 or len(alive) == 1:
            return alive[int(np.argmin(e))], c
        keep = max(1, int(np.ceil(len(alive) / eta)))
        alive = [alive[i] for i in np.argsort(e, kind="stable")[:keep]]
    return alive[0], c


def hyperband(err, cost, m, rng, eta=3):
    # rungs available: 1/16, 1/8, 1/4, 1/2, 1; with eta=3 use 1/9~1/8 and 1/3~1/4 as rungs: brackets on [1/8, 1/4(~1/3), 1]
    brackets = [([0.125, 0.25, 1.0], 9), ([0.25, 1.0], 5), ([1.0], 3)]
    best, bval, c = None, np.inf, 0.0
    for rungs, n in brackets:
        idx = rng.choice(m, min(n, m), replace=False)
        i, cc = sh(err, cost, idx, rungs, eta); c += cc
        v = err[1.0][i]
        if v < bval:
            best, bval = i, v
    return best, c


def main(R=50):
    fid = load("results_fidelity_large"); big = load("results_large")
    b = big[["dataset", "family", "config_id", "cv_err", "train_err", "neg_margin_mean", "flip_rate_s03"]].rename(
        columns={"train_err": "train_err_m", "neg_margin_mean": "margin_m", "flip_rate_s03": "flip_m"})
    df = fid.drop(columns=[c for c in ("cv_err",) if c in fid]).merge(b, on=["dataset", "family", "config_id"], how="inner")
    tree = rule_model(df.dataset.unique())
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        g = g.reset_index(drop=True); m = len(g)
        if m < 15 or g.test_err.std() == 0:
            continue
        T = g.test_err.values; best = T.min()
        err = {r: g[f"lc_err_{r:.4f}"].values for r in FR}; cost = {r: g[f"lc_t_{r:.4f}"].fillna(0).values for r in FR}
        cv_cost = 5 * cost[1.0].sum()
        stats_cost = (g.t_fit_stats.fillna(0) + g.t_flip_rate.fillna(0)).values; train_cost = g.t_train.values
        score = tree.predict(np.column_stack([rk(g.train_err_m), rk(g.margin_m), rk(g.flip_m)]))
        order_rule = np.argsort(score, kind="stable")
        rng = np.random.RandomState(0)
        def rec(name, k, i, c, pre=None):
            rows.append(dict(task=f"{ds}/{fam}", family=fam, strategy=name, k=str(k) if k < m else "all", regret=100 * (T[i] - best), cost=c / cv_cost,
                             cost_pretrained=(pre if pre is not None else c) / cv_cost, m=m))
        for r in range(R):
            perm = rng.permutation(m)
            for k in (2, 3, 5, 8, 13, 20, m):
                sub = perm[:k]
                ho = err[1.0][sub]; i = sub[int(np.nanargmin(np.where(np.isnan(ho), np.inf, ho)))]
                rec("random search + hold-out", k, i, cost[1.0][sub].sum())
                i = sub[int(np.nanargmin(g.cv_err.values[sub]))]; rec("random search + 5-fold CV", k, i, 5 * cost[1.0][sub].sum())
            for eta, rungs in ((2, FR), (3, [0.0625, 0.25, 1.0])):
                for n0 in (8, 16, m):
                    idx = perm[:min(n0, m)]; i, c = sh(err, cost, idx, rungs, eta); rec(f"successive halving (eta={eta})", n0, i, c)
            i, c = hyperband(err, cost, m, rng); rec("Hyperband (eta=3)", m, i, c)
        # deterministic measure-based strategies
        allc = train_cost.sum() + stats_cost.sum(); prec = stats_cost.sum()
        rec("3-feature rule", 1, order_rule[0], allc, prec)
        for k in (2, 3, 5, 8):
            sl = order_rule[:k]; ho = err[1.0][sl]; i = sl[int(np.nanargmin(np.where(np.isnan(ho), np.inf, ho)))]
            rec("rule shortlist + hold-out", k, i, allc + cost[1.0][sl].sum(), prec + cost[1.0][sl].sum())
        rec("training error", 1, int(np.argmin(g.train_err_m.values + 1e-9 * np.arange(m))), allc, prec)
        rec("5-fold CV (all)", m, int(np.argmin(g.cv_err.values)), cv_cost)
    r = pd.DataFrame(rows); r.to_csv(f"{A}/hpo_runs.csv", index=False)
    curves = r.groupby(["strategy", "k"]).agg(regret=("regret", "mean"), cost=("cost", "median"),
                                              cost_pretrained=("cost_pretrained", "median"), n=("regret", "size")).reset_index()
    curves.to_csv(f"{A}/hpo_curves.csv", index=False)
    # best regret reachable within budget (training all candidates counted / pretrained)
    out = []
    for B in (0.05, 0.1, 0.2, 0.4, 1.0):
        for st, g in curves.groupby("strategy"):
            for col, lab in (("cost", "train"), ("cost_pretrained", "pretrained")):
                ok = g[g[col] <= B]
                out.append(dict(budget=B, strategy=st, scenario=lab, regret=ok.regret.min() if len(ok) else np.nan))
    b = pd.DataFrame(out); b.to_csv(f"{A}/hpo_budget.csv", index=False)
    print(curves.round(3).to_string())
    print(b[b.scenario == "train"].pivot(index="strategy", columns="budget", values="regret").round(2))
    print(b[b.scenario == "pretrained"].pivot(index="strategy", columns="budget", values="regret").round(2))
    print("tasks:", r.task.nunique())


if __name__ == "__main__":
    main()
