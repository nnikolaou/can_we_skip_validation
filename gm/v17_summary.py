"""Five-seed summary of v17: per-task metrics averaged over seeds, then means; paired comparisons with Wilcoxon over tasks
and a cluster bootstrap (resampling datasets) 95% interval for the mean regret difference.
-> analysis_5seed/v17_summary.csv, v17_tests.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = _ROOT
L = pd.concat([pd.read_csv(f"{ROOT}/sandbox/s{S}/analysis/v17_long.csv").assign(seed=S) for S in range(5)], ignore_index=True)
L["level"] = L.level.fillna("").astype(str)
K = ["setting", "coll", "level", "ds", "task", "measure"]
P = L.groupby(K).agg(rho=("rho", "mean"), regret=("regret", "mean"), cost=("cost", "median"), n_cand=("n_cand", "mean"), n_ref=("n_ref", "mean"), ns=("seed", "nunique")).reset_index()


def groups(P):
    """(name, frame) slices: collection; noise level; poison attack; and pooled internal+external."""
    for (s, c), g in P.groupby(["setting", "coll"]):
        yield s, c, "all", g
        if c in ("noise", "poison"):
            for lv, h in g.groupby("level"):
                yield s, c, lv, h
    for s, g in P[P.coll.isin(["internal", "external"])].groupby("setting"):
        yield s, "int+ext", "all", g


def boot(d, ds, B=2000, rng=np.random.default_rng(0)):
    u = np.unique(ds); idx = {k: np.where(ds == k)[0] for k in u}; m = []
    for _ in range(B):
        s = rng.choice(u, len(u)); ii = np.concatenate([idx[k] for k in s]); m.append(d[ii].mean())
    return np.percentile(m, [2.5, 97.5])


CONS = ["cR", "cRf", "cRk", "cS", "cSk", "cT"]
REFS = ["cv_err", "holdout20", "cv2_v16", "fcmi", "fcmi_bound_err", "fcmi_heldout_err", "v2", "v2s", "v2r2", "clean_val_err", "train_err"]
summ, tests = [], []
for s, c, lv, g in groups(P):
    for m, h in g.groupby("measure"):
        summ.append(dict(setting=s, coll=c, level=lv, measure=m, n=len(h), rho=h.rho.mean(), regret=h.regret.mean(), cost=h.cost.median()))
    W = g.pivot_table(index=["ds", "task"], columns="measure", values="regret"); Rr = g.pivot_table(index=["ds", "task"], columns="measure", values="rho")
    for a in CONS:
        if a not in W:
            continue
        for b in REFS:
            if b not in W:
                continue
            j = W[[a, b]].dropna(); r = Rr[[a, b]].dropna()
            if len(j) < 5:
                continue
            d = (j[a] - j[b]).values; ds = j.index.get_level_values(0).values
            lo, hi = boot(d, ds) if len(np.unique(ds)) >= 4 else (np.nan, np.nan)
            tests.append(dict(setting=s, coll=c, level=lv, a=a, b=b, n=len(j), reg_a=j[a].mean(), reg_b=j[b].mean(), diff=d.mean(), lo=lo, hi=hi,
                              p_reg=wilcoxon(d).pvalue if np.abs(d).sum() > 0 else np.nan, win=(d < 0).mean(), loss=(d > 0).mean(),
                              rho_a=r[a].mean(), rho_b=r[b].mean(), p_rho=wilcoxon(r[a] - r[b]).pvalue if (r[a] - r[b]).abs().sum() > 0 else np.nan))
pd.DataFrame(summ).to_csv(f"{ROOT}/analysis_5seed/v17_summary.csv", index=False)
pd.DataFrame(tests).to_csv(f"{ROOT}/analysis_5seed/v17_tests.csv", index=False)
print(len(summ), len(tests))
