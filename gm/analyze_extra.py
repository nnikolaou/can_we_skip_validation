"""Follow-up analyses: family-controlled conditional correlations, regime subgroups,
bootstrap CIs, and significance of combinations vs best single measure."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, wilcoxon

A = "analysis"
sc = pd.read_csv(f"{A}/task_scores.csv")
tm = pd.read_csv(f"{A}/task_meta.csv")
m = sc.merge(tm, on=["task", "dataset", "family"], how="left")
m["nn"] = m.family.isin(["mlp", "cnn"])

FEATS = ["log_n", "log_n_over_d", "n_classes", "intrinsic_dim", "fisher_f1", "n1_boundary", "linear_train_err",
         "true_label_noise", "frac_interpolating", "median_train_err", "min_test_err", "test_err_spread",
         "log_median_params_per_n"]


def partial_spearman(df, x, y, group):
    """Spearman correlation after removing group (family) means from the ranks of x and y."""
    d = df[[x, y, group]].dropna()
    if len(d) < 12:
        return np.nan, len(d)
    rx = pd.Series(rankdata(d[x]), index=d.index); ry = pd.Series(rankdata(d[y]), index=d.index)
    rx = rx - rx.groupby(d[group]).transform("mean"); ry = ry - ry.groupby(d[group]).transform("mean")
    if rx.std() == 0 or ry.std() == 0:
        return np.nan, len(d)
    return float(np.corrcoef(rx, ry)[0, 1]), len(d)


def _demean(r, codes):
    sums = np.bincount(codes, r); cnt = np.bincount(codes)
    return r - (sums / cnt)[codes]


rows = []
for meas, g in m.groupby("measure"):
    if len(g) < 25:
        continue
    for f in FEATS:
        d = g[[f, "rho", "family"]].dropna()
        if len(d) < 12:
            continue
        codes = pd.factorize(d.family)[0]
        rx = _demean(rankdata(d[f]), codes); ry = _demean(rankdata(d.rho), codes)
        if rx.std() == 0 or ry.std() == 0:
            continue
        r = float(np.corrcoef(rx, ry)[0, 1])
        rng = np.random.RandomState(0); null = np.empty(500)
        idx_by = [np.where(codes == c)[0] for c in np.unique(codes)]
        for b in range(500):
            ryp = ry.copy()
            for ix in idx_by:
                ryp[ix] = ry[rng.permutation(ix)]
            null[b] = np.corrcoef(rx, ryp)[0, 1]
        p = (np.sum(np.abs(null) >= abs(r)) + 1) / 501
        rows.append(dict(measure=meas, meta_feature=f, partial_rho=r, p_perm=p, n_tasks=len(d)))
pc = pd.DataFrame(rows)
p = pc.p_perm.values; o = np.argsort(p); q = np.empty_like(p)
q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
pc["q_bh"] = np.clip(q, 0, 1)
pc.to_csv(f"{A}/conditional_partial.csv", index=False)

# ---- regime subgroups for the measures most people would consider
REG = {
    "all tasks": lambda d: d.family.notna(),
    "few interpolators (<25%)": lambda d: d.frac_interpolating < 0.25,
    "many interpolators (>=50%)": lambda d: d.frac_interpolating >= 0.5,
    "small n (<=500)": lambda d: d.n <= 500,
    "large n (>=1500)": lambda d: d.n >= 1500,
    "low label noise (<=5%)": lambda d: d.true_label_noise <= 0.05,
    "high label noise (>=20%)": lambda d: d.true_label_noise >= 0.2,
    "real data": lambda d: d.source == "real",
    "synthetic data": lambda d: d.source == "synthetic",
}
rows = []
for name, cond in REG.items():
    g = m[cond(m)]
    for (fam, meas), h in g.groupby(["family", "measure"]):
        if len(h) >= 3:
            rows.append(dict(regime=name, family=fam, measure=meas, mean_rho=h.rho.mean(), n_tasks=len(h)))
    for meas, h in g.groupby("measure"):
        rows.append(dict(regime=name, family="ALL", measure=meas, mean_rho=h.rho.mean(), n_tasks=len(h)))
pd.DataFrame(rows).to_csv(f"{A}/regimes.csv", index=False)

# ---- bootstrap CIs (resampling datasets) of mean rho per family x measure
rng = np.random.RandomState(1); rows = []
for (fam, meas), g in sc.groupby(["family", "measure"]):
    x = g.rho.values
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    rows.append(dict(family=fam, measure=meas, mean_rho=x.mean(), lo=np.percentile(bs, 2.5),
                     hi=np.percentile(bs, 97.5), n=len(x)))
pd.DataFrame(rows).to_csv(f"{A}/bootstrap_ci.csv", index=False)

# ---- combinations: paired Wilcoxon vs best single (train-chosen) and vs train_err
cb = pd.read_csv(f"{A}/combinations_lodo.csv")
rows = []
for pool, g in cb.groupby("pool"):
    piv = g.pivot_table(index="task", columns="strategy", values="rho")
    pivr = g.pivot_table(index="task", columns="strategy", values="regret")
    for s in piv.columns:
        d1 = piv[s] - piv["best_single(train-chosen)"]
        try:
            p1 = wilcoxon(d1.dropna()).pvalue if (d1.dropna() != 0).any() else 1.0
        except ValueError:
            p1 = 1.0
        rows.append(dict(pool=pool, strategy=s, mean_rho=piv[s].mean(), mean_regret=pivr[s].mean(),
                         delta_vs_best_single=d1.mean(), p_vs_best_single=p1, n_tasks=piv[s].notna().sum(),
                         chosen_single=g.chosen_single.mode().iat[0], greedy_mode=g.greedy.mode().iat[0]))
pd.DataFrame(rows).to_csv(f"{A}/combinations_summary.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
print(pc[pc.q_bh < 0.1].sort_values("p_perm").round(3).to_string())
