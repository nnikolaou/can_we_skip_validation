"""Extension 3: a one-line selection rule distilled from the meta-model.

    score = rank(training error) + lambda * rank(flip rate under input noise)        (lower = better)

with within-task ranks scaled to [0, 1]. lambda is either fixed (1) or chosen leave-one-dataset-out on a grid.
Variants: flip rate at sigma = 0.1 or 0.3, and training NLL in place of training error.
Compared, on identical tasks, with training error alone, the tree / boosted meta-models (leave-one-dataset-out
predictions from gm.v2_analysis) and 5-fold CV.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .analyze import regret, MIN_MODELS

A = "analysis"
GRID = [0.0, 0.25, 0.5, 1.0, 2.0]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).fillna(0.5).values


def task_table(df, pool):
    rows = []
    for k, g in df.groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        rows.append((k, g))
    return rows


def score_fn(g, fit_col, stab_col, lam):
    """lam numeric: additive ranks. lam = ('veto', q): training-error rank plus a penalty of 1 for the q most
    unstable candidates. lam = ('lex', band): training error rounded to `band`, ties broken by stability."""
    if isinstance(lam, tuple) and lam[0] == "veto":
        return rk(g[fit_col]) + (rk(g[stab_col]) >= 1 - lam[1]).astype(float)
    if isinstance(lam, tuple) and lam[0] == "lex":
        e = np.round(g[fit_col].values / lam[1]) * lam[1]
        return rk(e) + 1e-3 * rk(g[stab_col])
    return rk(g[fit_col]) + lam * rk(g[stab_col])


def evaluate(tasks, fit_col, stab_col, lam):
    out = []
    for k, g in tasks:
        s = score_fn(g, fit_col, stab_col, lam)
        t = g.test_err.values
        out.append(dict(task=k, dataset=g.dataset.iloc[0], rho=spearmanr(s, t).correlation if np.std(s) > 0 else 0.0,
                        regret=regret(s, t)))
    return pd.DataFrame(out)


def lodo_lambda(tasks, fit_col, stab_col):
    """Choose lambda on all other datasets, evaluate on the held-out one."""
    per = {lam: evaluate(tasks, fit_col, stab_col, lam) for lam in GRID}
    dsets = sorted(per[GRID[0]].dataset.unique()); rows = []
    for d in dsets:
        best = max(GRID, key=lambda l: per[l][per[l].dataset != d].rho.mean())
        r = per[best][per[best].dataset == d].copy(); r["lam"] = best; rows.append(r)
    return pd.concat(rows)


def main():
    df = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    df["task"] = df.dataset + "/" + df.family
    pools = {"cross-family": df.assign(task=df.dataset + "/ALL", family="ALL")}
    for f in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        pools[f] = df[df.family == f]
    lodo = pd.read_csv(f"{A}/v2_lodo_tasks.csv")
    rows, detail = [], []
    for pool, d in pools.items():
        tasks = task_table(d, pool)
        variants = {"train_err": None,
                    "rule: E + flip(0.3), lambda=1": ("train_err", "flip_rate_s03", 1.0),
                    "rule: E + flip(0.1), lambda=1": ("train_err", "flip_rate_s01", 1.0),
                    "rule: E + flip(0.3), lambda LODO": ("train_err", "flip_rate_s03", "lodo"),
                    "rule: NLL + flip(0.3), lambda=1": ("train_nll", "flip_rate_s03", 1.0),
                    "veto: E, drop 10% least stable (flip 0.3)": ("train_err", "flip_rate_s03", ("veto", 0.10)),
                    "veto: E, drop 20% least stable (flip 0.3)": ("train_err", "flip_rate_s03", ("veto", 0.20)),
                    "lex: E (1-pt bands), ties by flip(0.3)": ("train_err", "flip_rate_s03", ("lex", 0.01)),
                    "lex: E (2-pt bands), ties by flip(0.3)": ("train_err", "flip_rate_s03", ("lex", 0.02)),
                    "lex: E (1-pt bands), ties by NLL": ("train_err", "train_nll", ("lex", 0.01))}
        res = {}
        for name, v in variants.items():
            if v is None:
                r = evaluate(tasks, "train_err", "train_err", 0.0)
            elif isinstance(v[2], str) and v[2] == "lodo":
                r = lodo_lambda(tasks, v[0], v[1])
            else:
                if d[v[0]].notna().mean() < 0.8 or d[v[1]].notna().mean() < 0.8:
                    continue
                r = evaluate(tasks, *v)
            res[name] = r.set_index("task")
        lab = "cross-family" if pool == "cross-family" else pool
        for st in ["tree|rank", "gbm|rank"]:
            g = lodo[(lodo.label == lab) & (lodo.strategy == st)].set_index("task")
            res[f"meta-model {st}"] = g[["rho", "regret"]]
        cvr = lodo[(lodo.label == lab) & (lodo.strategy == "tree|rank")].set_index("task")
        res["5-fold CV"] = cvr[["rho_cv"]].rename(columns={"rho_cv": "rho"})
        common = sorted(set.intersection(*[set(r.index) for r in res.values()]))
        base = res["train_err"].loc[common, "rho"]
        for name, r in res.items():
            x = r.loc[common, "rho"]
            p = wilcoxon(x - base).pvalue if name != "train_err" and (x - base).abs().sum() > 0 else np.nan
            rows.append(dict(pool=pool, method=name, rho=x.mean(), regret=r.loc[common, "regret"].mean() if "regret" in r else np.nan,
                             p_vs_train_err=p, n=len(common),
                             lam_mode=float(r.lam.mode().iat[0]) if "lam" in r else np.nan))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/simple_rule.csv", index=False)
    piv = out.pivot(index="method", columns="pool", values="rho").round(2)
    print(piv.to_string())
    print(out[out.method.str.contains("LODO")][["pool", "lam_mode"]].to_string())
    return out


if __name__ == "__main__":
    main()


def small_tree(depth=3, feats=("train_err", "neg_margin_mean", "flip_rate_s03")):
    """A printable 3-feature, depth-3 regression tree on within-task ranks, trained leave-one-dataset-out."""
    from sklearn.tree import DecisionTreeRegressor, export_text
    df = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    pools = {"cross-family": df.assign(task=df.dataset + "/ALL", family="ALL")}
    for f in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        pools[f] = df[df.family == f].assign(task=lambda x: x.dataset + "/" + x.family)
    rows, texts = [], {}
    for pool, d in pools.items():
        T = []
        for k, g in d.groupby("task"):
            if len(g) < MIN_MODELS or g.test_err.std() == 0:
                continue
            X = np.column_stack([rk(g[f]) for f in feats]); y = rk(g.test_err); T.append((k, g.dataset.iloc[0], X, y, g.test_err.values))
        for dset in sorted({t[1] for t in T}):
            tr = [t for t in T if t[1] != dset]; te = [t for t in T if t[1] == dset]
            m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=0).fit(
                np.vstack([t[2] for t in tr]), np.concatenate([t[3] for t in tr]))
            for k, _, X, y, te_err in te:
                p = m.predict(X)
                rows.append(dict(pool=pool, task=k, rho=spearmanr(p, te_err).correlation if np.std(p) > 0 else 0.0,
                                 regret=regret(p, te_err)))
        full = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=0).fit(
            np.vstack([t[2] for t in T]), np.concatenate([t[3] for t in T]))
        texts[pool] = export_text(full, feature_names=list(feats), decimals=2)
    r = pd.DataFrame(rows); r.to_csv(f"{A}/simple_rule_small_tree_tasks.csv", index=False)
    s = r.groupby("pool").agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/simple_rule_small_tree.csv", index=False)
    open(f"{A}/simple_rule_small_tree.txt", "w").write("\n\n".join(f"== {k}\n{v}" for k, v in texts.items()))
    return s, texts


if __name__ == "__main__" and os.environ.get("SMALL_TREE"):
    s, t = small_tree(); print(s.round(3).to_string()); print(t["cross-family"])
