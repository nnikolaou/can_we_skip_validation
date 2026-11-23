"""Summaries for the meta-model experiment: gap closed, significance, conditions, interpretation."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata, spearmanr
A = "analysis"
r = pd.read_csv(f"{A}/metamodel_lodo.csv")
sc = pd.read_csv(f"{A}/task_scores.csv"); scx = pd.read_csv(f"{A}/task_scores_crossfamily.csv")
RES = {"cv_err", "loo_err", "oob_err", "loo_sq", "gcv", "cp"}
GEN = ["train_err", "train_nll", "neg_margin10", "neg_margin_mean", "dof", "aic", "aicc", "bic",
       "flip_rate_s01", "flip_rate_s03", "input_sens", "rand_label_fit", "param_count"]

# hindsight-best single measure per pool (best mean rho over all tasks of that pool, non-resampling)
def hindsight(pool):
    if pool.startswith("ALL(cross"):
        s = scx[scx.measure.isin(GEN)].copy(); s["task"] = s.dataset + "/ALL"
    elif pool.startswith("ALL(within"):
        s = sc[sc.measure.isin(GEN)]
    else:
        s = sc[(sc.family == pool) & ~sc.measure.isin(RES)]
    ntask = s.task.nunique()
    cov = s.groupby("measure").task.nunique() >= 0.9 * ntask
    best = s[s.measure.isin(cov[cov].index)].groupby("measure").rho.mean().idxmax()
    return best, s[s.measure == best].set_index("task")[["rho", "regret"]]

rows, per_task = [], []
for pool, g in r.groupby("pool"):
    bname, b = hindsight(pool)
    piv = g.pivot_table(index="task", columns="strategy", values="rho")
    pr = g.pivot_table(index="task", columns="strategy", values="regret")
    piv["best_single(hindsight)"] = b.rho.reindex(piv.index); pr["best_single(hindsight)"] = b.regret.reindex(pr.index)
    piv = piv[piv["best_single(hindsight)"].notna()]; pr = pr.loc[piv.index]
    cv = piv["cv_err (reference)"]; hb = piv["best_single(hindsight)"]
    for s in piv.columns:
        x = piv[s]
        def p(a, c):
            d = (a - c).dropna()
            return wilcoxon(d).pvalue if (d != 0).sum() > 5 else np.nan
        rows.append(dict(pool=pool, strategy=s, rho=x.mean(), regret=pr[s].mean(),
                         gap_closed=(x.mean() - hb.mean()) / (cv.mean() - hb.mean()),
                         p_vs_hindsight=p(x, hb), p_vs_cv=p(x, cv),
                         win_vs_hindsight=np.mean(x > hb), within05_of_cv=np.mean(x >= cv - 0.05),
                         hindsight_measure=bname, n=x.notna().sum()))
    for s in ["ridge|ztask", "ridge|rank", "tree|rank", "tree|ztask", "gbm|rank"]:
        for t in piv.index:
            per_task.append(dict(pool=pool, task=t, strategy=s, gain=piv.loc[t, s] - hb.loc[t],
                                 shortfall=cv.loc[t] - piv.loc[t, s], rho=piv.loc[t, s]))
S = pd.DataFrame(rows); S.to_csv(f"{A}/metamodel_summary.csv", index=False)
PT = pd.DataFrame(per_task); PT.to_csv(f"{A}/metamodel_per_task.csv", index=False)
pd.set_option("display.width", 250)
keep = ["best_single(hindsight)", "best_single(train-chosen)", "train_err", "ridge|rank", "ridge|ztask", "ridge|raw",
        "tree|rank", "tree|ztask", "tree|raw", "tree|rank+meta", "gbm|rank", "gbm|rank+meta", "cv_err (reference)"]
for col in ["rho", "gap_closed", "p_vs_hindsight", "p_vs_cv", "regret"]:
    print("==", col); print(S[S.strategy.isin(keep)].pivot(index="strategy", columns="pool", values=col).loc[keep].round(3).to_string())
print(S.groupby("pool").hindsight_measure.first())
