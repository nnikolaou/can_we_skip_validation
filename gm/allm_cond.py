"""Family-controlled moderators (Supp 'conditions') for every measure: per-task Spearman rho on the original collection
(five seeds), partial Spearman with each training-data-only task descriptor after removing family means, permutation p
(500 within-family permutations), BH q over all (measure, descriptor) pairs. -> analysis_5seed/allm/conditional_partial_all.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from .combo_full import frames, RESAMP, NONMEAS
from .coverage import META
R = _ROOT
FEATS = ["log_n", "log_n_over_d", "n_classes", "intrinsic_dim", "fisher_f1", "n1_boundary", "linear_train_err",
         "true_label_noise", "frac_interpolating", "median_train_err", "min_test_err", "test_err_spread", "log_median_params_per_n"]
tm = pd.read_csv(f"{R}/analysis_5seed/task_meta.csv")
orig = set(tm.dataset)
rows = []
for S in range(5):
    fr, M = frames(S)
    Ms = [m for m in M if m not in NONMEAS and not m.startswith("t_") and m not in META] + ["cons_task"]
    I = fr["internal"]; I = I[I.dataset.isin(orig)]
    for (ds, fam), g in I.groupby(["dataset", "family"]):
        T = g.test_err.values.astype(float)
        if len(g) < 6 or np.std(T) == 0:
            continue
        for m in Ms:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce")
            if x.notna().mean() < 0.9 or x.std() == 0:
                continue
            rows.append(dict(seed=S, dataset=ds, family=fam, measure=m, rho=spearmanr(x.fillna(x.median()), T).correlation))
    print("seed", S, len(rows), flush=True)
sc = pd.DataFrame(rows).groupby(["dataset", "family", "measure"]).rho.mean().reset_index()
m = sc.merge(tm, on=["dataset", "family"], how="left")


def demean(r, codes):
    s = np.bincount(codes, r); c = np.bincount(codes); return r - (s / c)[codes]


out = []
for meas, g in m.groupby("measure"):
    if len(g) < 25:
        continue
    for f in FEATS:
        d = g[[f, "rho", "family"]].dropna()
        if len(d) < 12:
            continue
        codes = pd.factorize(d.family)[0]
        rx = demean(rankdata(d[f]), codes); ry = demean(rankdata(d.rho), codes)
        if rx.std() == 0 or ry.std() == 0:
            continue
        r = float(np.corrcoef(rx, ry)[0, 1]); rng = np.random.RandomState(0); null = np.empty(500)
        idx = [np.where(codes == c)[0] for c in np.unique(codes)]
        for b in range(500):
            ryp = ry.copy()
            for ix in idx:
                ryp[ix] = ry[rng.permutation(ix)]
            null[b] = np.corrcoef(rx, ryp)[0, 1]
        out.append(dict(measure=meas, meta_feature=f, partial_rho=r, p_perm=(np.sum(np.abs(null) >= abs(r)) + 1) / 501, n_tasks=len(d)))
pc = pd.DataFrame(out); p = pc.p_perm.values; o = np.argsort(p); q = np.empty_like(p)
q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
pc["q_bh"] = np.clip(q, 0, 1)
pc.to_csv(f"{R}/analysis_5seed/allm/conditional_partial_all.csv", index=False)
print(pc.sort_values("p_perm").head(30).round(3).to_string())
