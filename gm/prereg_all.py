"""The eight hypotheses of the external test, re-evaluated with EVERY measure (five seeds).

The frozen artefacts (printable rule on 3 measures, meta-model on the 13 measures defined for every family at the time,
validation-free detector) are evaluated in gm/prereg.py. Here every artefact is refitted on the internal data only with
every measure and applied once to the external collection:
  H1  depth-3 tree on every training-data-only measure vs training error (cross-family)
  H2  LightGBM meta-model on every training-data-only measure vs the best single such measure, chosen on internal data
  H3  CV vs the best training-data-only measure (within / across families)
  H4  every complexity measure: mean within-family rho < 0
  H5  learned validation-free detector on task-level statistics of every training-data-only measure; right|flagged
      over every complexity measure
  H6  hold-out share detector AUROC
  H7  every complexity measure ranks correctly more often when the gap dominates
  H8  k-NN LOO and RF OOB within 0.1 of CV
Output: analysis_5seed/allm/prereg_all.csv and mlj/tables/prereg_all_numbers.tex.
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from .combo_full import frames
from .meta_extra_all import pools_for
from .allm_reanalysis import complexity_measures, share_pairs

R = _ROOT; OUT = f"{R}/analysis_5seed/allm"
EXTRA = ["cv_err", "loo_err", "oob_err", "train_err", "train_nll", "holdout20"]


def rho_rows(F, setting, fs, S, coll):
    rows = []
    F = F.assign(task=F.dataset + "/" + (F.family if setting == "within" else "ALL"))
    for t, g in F.groupby("task"):
        T = g.test_err.astype(float)
        if len(g) < 6 or T.std() == 0:
            continue
        for m in fs + EXTRA:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce")
            if x.notna().mean() < 0.9 or x.std() == 0 or not np.isfinite(x.dropna()).all():
                continue
            rows.append(dict(seed=S, coll=coll, setting=setting, task=t, family=g.family.iloc[0] if setting == "within" else "ALL",
                             measure=m, rho=spearmanr(x.fillna(x.median()), T).correlation))
    return rows


def det_rows(F, cplx, fs, meta, S, coll):
    rows = []
    for (ds, fam), g in F.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        E = g.train_err.values.astype(float); G = (g.test_err - g.train_err).values.astype(float)
        sE, sG = E.std(ddof=1), G.std(ddof=1); share = sG ** 2 / (sG ** 2 + sE ** 2 + 1e-12)
        f = dict(seed=S, coll=coll, dataset=ds, family=fam, share=share, sE=sE, meanE=E.mean(), frac_interp=np.mean(E <= 1e-9),
                 log_n=np.log10(meta.loc[ds, "n"]))
        for m in fs:
            x = pd.to_numeric(g[m], errors="coerce").values if m in g else np.full(len(g), np.nan)
            ok = np.isfinite(x)
            f[f"c_{m}"] = spearmanr(x[ok], E[ok]).correlation if ok.sum() > 3 and np.std(x[ok]) > 0 and np.std(E[ok]) > 0 else 0.0
        h = g.holdout20.values.astype(float) if "holdout20" in g else np.full(len(g), np.nan)
        f["ho_raw"] = np.var(h - E, ddof=1) / (np.var(h - E, ddof=1) + sE ** 2 + 1e-12) if np.isfinite(h).all() else np.nan
        rows.append(f)
    return rows


def main():
    meta = pd.read_csv(f"{R}/sandbox/s0/analysis/meta_all.csv").set_index("dataset")
    RH, DT, SP = [], [], []
    for S in range(5):
        fr, M = frames(S)
        cplx = complexity_measures(M)
        free = {st: pools_for(fr, M, st) for st in ("cross", "within")}
        fx = free["cross"]["ALL"][2]
        fw = sorted({m for v in free["within"].values() for m in v[2]})
        for coll in ("internal", "external"):
            F = fr[coll]
            RH += rho_rows(F, "cross", fx, S, coll) + rho_rows(F, "within", fw, S, coll)
            DT += det_rows(F, cplx, fw, meta, S, coll)
            for r in share_pairs(F, cplx):
                r["seed"] = S; r["coll"] = coll; SP.append(r)
        print("seed", S, len(fx), len(fw), len(cplx), flush=True)
    RH = pd.DataFrame(RH); RH.to_csv(f"{OUT}/prereg_all_rho_raw.csv", index=False)
    DT = pd.DataFrame(DT); DT.to_csv(f"{OUT}/prereg_all_det_raw.csv", index=False)
    SP = pd.DataFrame(SP); SP.to_csv(f"{OUT}/prereg_all_share_raw.csv", index=False)
    pd.Series(dict(fx=",".join(fx), fw=",".join(fw), cplx=",".join(cplx))).to_csv(f"{OUT}/prereg_all_sets.csv")


def one_sided(a, b):
    d = (np.asarray(a) - np.asarray(b)); d = d[np.isfinite(d)]
    return float(wilcoxon(d, alternative="greater").pvalue) if (d != 0).any() else 1.0


def summary():
    RH = pd.read_csv(f"{OUT}/prereg_all_rho_raw.csv")
    sets = pd.read_csv(f"{OUT}/prereg_all_sets.csv", index_col=0).iloc[:, 0]
    fx, fw, cplx = sets.fx.split(","), sets.fw.split(","), sets.cplx.split(",")
    T = RH.groupby(["coll", "setting", "task", "family", "measure"]).rho.mean().reset_index()
    P = T.pivot_table(index=["coll", "setting", "task", "family"], columns="measure", values="rho").reset_index()
    res = {}
    # H1 depth-3 tree (every training-data-only measure) vs training error, cross
    t3 = pd.read_csv(f"{OUT}/meta_extra_tree3_raw.csv")
    t3 = t3[(t3.setting == "cross") & (t3.fset == "free") & t3.coll.isin(["internal", "external"])]
    t3 = t3.groupby(["coll", "task"]).rho.mean().rename("tree").reset_index()
    for c in ("internal", "external"):
        X = P[(P.coll == c) & (P.setting == "cross")].merge(t3[t3.coll == c], on=["coll", "task"])
        res[f"H1_{c}"] = (X.tree.mean(), X.train_err.mean(), one_sided(X.tree, X.train_err))
    # H2 meta-model vs best single training-data-only measure (chosen internally)
    I = P[(P.coll == "internal") & (P.setting == "cross")]
    best = max([m for m in fx if m in I], key=lambda m: I[m].mean())
    cf = pd.read_csv(f"{R}/analysis_5seed/combo_full_tasks.csv")
    cf = cf[(cf.setting == "cross") & (cf.fset == "free") & (cf.learner == "lgbm")][["coll", "task", "rho"]].rename(columns={"rho": "meta"})
    for c in ("internal", "external"):
        X = P[(P.coll == c) & (P.setting == "cross")].merge(cf[cf.coll == c], on=["coll", "task"])
        res[f"H2_{c}"] = (X.meta.mean(), X[best].mean(), one_sided(X.meta, X[best]))
    res["H2_best"] = best
    # H3 CV vs best training-data-only measure (best by mean on that collection), within / across
    for c in ("internal", "external"):
        for st, fs in (("within", fw), ("cross", fx)):
            X = P[(P.coll == c) & (P.setting == st)]
            b = max([m for m in fs if m in X and X[m].notna().sum() >= 0.5 * len(X)], key=lambda m: X[m].mean())
            ok = X[b].notna()
            res[f"H3_{c}_{st}"] = (X.cv_err[ok].mean(), X[b][ok].mean(), one_sided(X.cv_err[ok], X[b][ok]), b)
    # H4 every complexity measure within families
    for c in ("internal", "external"):
        X = P[(P.coll == c) & (P.setting == "within")]
        ms = [m for m in cplx if m in X and X[m].notna().sum() >= 10]
        means = {m: X[m].mean() for m in ms}
        neg = [m for m in ms if means[m] < 0]
        pv = {m: float(wilcoxon(X[m].dropna(), alternative="less").pvalue) for m in ms}
        # Holm
        o = sorted(ms, key=lambda m: pv[m]); k = len(o); sig = set()
        for i, m in enumerate(o):
            if pv[m] * (k - i) < 0.05:
                sig.add(m)
            else:
                break
        res[f"H4_{c}"] = (len(ms), len(neg), len(sig & set(neg)), float(np.median(list(means.values()))),
                          min(means.values()), max(means.values()))
    # H5 learned validation-free detector on every training-data-only measure; H6 hold-out detector
    D = pd.read_csv(f"{OUT}/prereg_all_det_raw.csv")
    D["gd"] = (D.share > 0.5).astype(int)
    feats = [c for c in D.columns if c.startswith("c_")] + ["sE", "meanE", "frac_interp", "log_n"]
    fam = pd.get_dummies(D.family, prefix="fam").astype(float)
    X = pd.concat([D[feats], fam], axis=1).fillna(0).values; y = D.gd.values
    p = np.full(len(D), np.nan)
    inn = (D.coll == "internal").values
    for ds in D[inn].dataset.unique():
        tr = inn & (D.dataset != ds).values; te = inn & (D.dataset == ds).values
        sc = StandardScaler().fit(X[tr]); p[te] = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
    sc = StandardScaler().fit(X[inn]); p[~inn] = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(X[inn]), y[inn]).predict_proba(sc.transform(X[~inn]))[:, 1]
    D["p_det"] = p
    SP = pd.read_csv(f"{OUT}/prereg_all_share_raw.csv").merge(D[["seed", "coll", "dataset", "family", "p_det"]], on=["seed", "coll", "dataset", "family"])
    for c in ("internal", "external"):
        d = D[D.coll == c]; s = SP[SP.coll == c]; fl = s.p_det > 0.5
        ok = d.ho_raw.notna()
        res[f"H5_{c}"] = (roc_auc_score(d.gd, d.p_det), (s[fl].spearman_T > 0).mean(), (s[~fl].spearman_T > 0).mean())
        res[f"H6_{c}"] = roc_auc_score(d.gd[ok], d.ho_raw[ok])
        res[f"H7_{c}"] = ((s[s.share > 0.5].spearman_T > 0).mean(), (s[s.share <= 0.5].spearman_T > 0).mean(), len(s), s.measure.nunique())
    # H8 shortcuts
    for c in ("internal", "external"):
        X = P[(P.coll == c) & (P.setting == "within")]
        k = X[X.family == "knn"]; r = X[X.family == "rf"]
        res[f"H8_{c}"] = (k.loo_err.mean(), k.cv_err.mean(), r.oob_err.mean(), r.cv_err.mean())
    pd.Series({k: str(v) for k, v in res.items()}).to_csv(f"{OUT}/prereg_all.csv")
    for k, v in res.items():
        print(k, v)
    return res


if __name__ == "__main__":
    import sys
    (summary if "summary" in sys.argv else main)()
