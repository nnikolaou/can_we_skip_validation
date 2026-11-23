"""Within-family comparison of every measure (and the LODO meta-model) with 5-fold CV: analysis/v9_vs_cv_*.csv (Table tab:vscv). Run after gm.v9_analysis."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, wilcoxon
from gm import v9_analysis as v
df = v.build()
S = pd.read_csv("analysis/v9_ltr_scores.csv"); S = S[(S.setting == "within") & (S.kind == "reg")].set_index("idx").s
df["meta_lodo"] = S.reindex(df.index)
skip = {"test_err","test_err_shift","test_nll","gen_gap","config_id","seed","n_train","fit_seconds","t_train","cv_err","test_err_ho80","test_err_cvfold","test_err_cvens"}
cols = [c for c in df.select_dtypes("number").columns if c not in skip and not c.startswith(("t_","h_","test_","n_"))]
rows = []
for (ds, fam), g in df.groupby(["dataset","family"]):
    if len(g) < 6 or g.test_err.std() == 0 or g.cv_err.isna().any(): continue
    T = g.test_err.values; best = T.min()
    rc = spearmanr(g.cv_err, T).correlation; regc = 100*(T[np.isclose(g.cv_err.values, g.cv_err.min(), rtol=0, atol=1e-12)].mean() - best)
    for c in cols:
        x = g[c].values.astype(float)
        if np.isnan(x).any() or np.nanstd(x) == 0: continue
        rows.append(dict(ds=ds, fam=fam, coll=g.coll.iloc[0], n=g.n_train.iloc[0], m=c, rho=spearmanr(x, T).correlation, rho_cv=rc,
                         reg=100*(T[np.isclose(x, np.nanmin(x), rtol=0, atol=1e-12)].mean() - best), reg_cv=regc))
R = pd.DataFrame(rows); R.to_csv("analysis/v9_vs_cv_tasks.csv", index=False)
out = []
for (fam, m), g in R.groupby(["fam","m"]):
    if len(g) < 30: continue
    d = g.rho - g.rho_cv; dr = g.reg_cv - g.reg
    out.append(dict(fam=fam, m=m, tasks=len(g), rho=g.rho.mean(), rho_cv=g.rho_cv.mean(), d_rho=d.mean(),
        p_rho=wilcoxon(d).pvalue if d.abs().sum() else 1, win_rho=(d>0).mean(), reg=g.reg.mean(), reg_cv=g.reg_cv.mean(),
        p_reg=wilcoxon(dr).pvalue if dr.abs().sum() else 1, win_reg=((dr>0)+0.5*(dr==0)).mean()))
O = pd.DataFrame(out); O.to_csv("analysis/v9_vs_cv_family.csv", index=False)
pd.set_option("display.width", 250)
top = O.sort_values("d_rho", ascending=False).groupby("fam").head(3)
print(top.round(3).sort_values(["fam","d_rho"], ascending=[True,False]).to_string(index=False))
print("\nbetter than CV (mean rho higher OR mean regret lower):")
print(O[(O.d_rho > 0) | (O.reg < O.reg_cv)].round(3).to_string(index=False))
# by n for meta and shortcuts
R["nb"] = pd.cut(R.n, [0, 400, 999, 1e9])
for m in ["meta_lodo", "train_err", "train_nll", "loo_err", "oob_err", "gcv", "evidence"]:
    g = R[R.m == m]
    if len(g): print(m, g.groupby(["fam","nb"], observed=True).apply(lambda x: pd.Series(dict(t=len(x), drho=(x.rho-x.rho_cv).mean(), dreg=(x.reg_cv-x.reg).mean()))).round(2).to_string())
