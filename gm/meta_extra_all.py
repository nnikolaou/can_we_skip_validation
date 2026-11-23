"""Every-measure versions of the meta-model companions of Section "Meta-models" (five seeds, internal LODO, external frozen):
  tree3     depth-3 regression tree (the size of a printable rule) on all training-data-only measures / + refit-based
  simple    simple combinations: best single measure chosen on training datasets, rank average of all / of the top 3,
            greedy subset (<= 3), ridge on ranks, pairwise logistic ranking
  shap      mean |SHAP| of the cross-family LightGBM meta-model (all internal data)
  partial   marginal and partial (given training error) Spearman correlation of each measure with test error
            (within-task ranks, cross-family pools)
  cascade   shortlist the top-k candidates of the meta-model (LODO predictions) or of training error, choose among them by CV
Feature sets as in gm.combo_full: 'free' = every training-data-only measure available for > 80% of the pool's candidates,
'all' = free + refit-based measures + consensus criterion. Output analysis_5seed/allm/meta_extra_*.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.linear_model import Ridge, LogisticRegression
import lightgbm as lgb
from .combo_full import frames, RESAMP, MULTI, NONMEAS, META, rk, X_, learners, regret_pts, GEN13

R = _ROOT; OUT = f"{R}/analysis_5seed/allm"


def pools_for(fr, M, setting):
    cand = [m for m in M if m not in RESAMP and m not in NONMEAS and not m.startswith("t_") and m not in META]
    I = fr["internal"]; E = fr["external"]
    if setting == "cross":
        I = I.assign(task=I.dataset + "/ALL", fam="ALL"); E = E.assign(task=E.dataset + "/ALL", fam="ALL")
        pools = {"ALL": (I, E)}
    else:
        I = I.assign(task=I.dataset + "/" + I.family, fam=I.family); E = E.assign(task=E.dataset + "/" + E.family, fam=E.family)
        pools = {f: (I[I.fam == f], E[E.fam == f]) for f in sorted(I.fam.unique()) if I[I.fam == f].dataset.nunique() >= 10}
    out = {}
    for pool, (Ip, Ep) in pools.items():
        ti = [(t, g) for t, g in Ip.groupby("task") if len(g) >= 6 and g.test_err.std() > 0]
        te = [(t, g) for t, g in Ep.groupby("task") if len(g) >= 6 and g.test_err.std() > 0]
        cov = lambda m: Ip[m].notna().mean() if m in Ip else 0
        cons = "cons_ds" if setting == "cross" else "cons_task"
        elig = [m for m in cand if cov(m) > 0.8]
        # as in gm.combo_full: across families the measures defined for every family are kept even where a family lacks them
        base = [m for m in GEN13 if m in Ip] if setting == "cross" else []
        free = base + [m for m in elig if m not in MULTI and m not in base]
        allf = free + [m for m in elig if m in MULTI] + ([cons] if cov(cons) > 0.8 else [])
        out[pool] = (ti, te, free, allf)
    return out


_C = {}


def XC(g, fs):
    k = (id(g), tuple(fs))
    if k not in _C:
        _C[k] = X_(g, fs)
    return _C[k]


def ev(p, g):
    T = g.test_err.values.astype(float)
    return (spearmanr(p, T).correlation if np.std(p) > 0 else 0.0), regret_pts(p, T)


def XY(tasks, fs):
    return np.vstack([XC(g, fs) for _, g in tasks]), np.concatenate([rk(g.test_err) for _, g in tasks])


def simple_strats(tr, fs):
    """fit the simple combinations on training tasks; return dict name -> scorer(g)"""
    X, y = XY(tr, fs)
    mats = [(XC(g, fs), rk(g.test_err)) for _, g in tr]
    def mrho(cols):
        return np.nanmean([spearmanr(Xg[:, cols].mean(1), yg).correlation if np.std(Xg[:, cols].mean(1)) > 0 else 0.0 for Xg, yg in mats])
    rho = np.array([mrho([j]) for j in range(len(fs))])
    rho = np.nan_to_num(rho, nan=-9); order = np.argsort(-rho)
    sel, best = [], -9
    for _ in range(3):
        cands = [(mrho(sel + [j]), j) for j in order[:15] if j not in sel]
        sc, j = max(cands)
        if sc <= best:
            break
        best = sc; sel.append(j)
    rid = Ridge(alpha=1.0).fit(X, y)
    rng = np.random.default_rng(0); D, L = [], []
    for Xg, yg in mats:
        for _ in range(60):
            i, j = rng.choice(len(yg), 2, replace=False)
            if yg[i] != yg[j]:
                D.append(Xg[i] - Xg[j]); L.append(int(yg[i] < yg[j]))
    pl = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(D), np.array(L))
    top = list(order[:3]); b0 = order[0]
    return {"best single (chosen on training datasets)": lambda g: XC(g, fs)[:, b0],
            "rank average, all measures": lambda g: XC(g, fs).mean(1),
            "rank average, top 3": lambda g: XC(g, fs)[:, top].mean(1),
            "greedy subset (<= 3)": lambda g: XC(g, fs)[:, sel].mean(1),
            "ridge on ranks": lambda g: rid.predict(XC(g, fs)),
            "pairwise logistic": lambda g: -XC(g, fs) @ pl.coef_[0]}


def main():
    os.makedirs(OUT, exist_ok=True)
    T3, SM, SH, PC, CA = [], [], [], [], []
    for S in range(5):
        fr, M = frames(S); _C.clear()
        for setting in ("cross", "within"):
            for pool, (ti, te, free, allf) in pools_for(fr, M, setting).items():
                _C.clear()
                dsets = sorted({g.dataset.iloc[0] for _, g in ti})
                for ds in dsets:
                    tr = [x for x in ti if x[1].dataset.iloc[0] != ds]; tt = [x for x in ti if x[1].dataset.iloc[0] == ds]
                    for fset, fs in (("free", free), ("all", allf)):
                        X, y = XY(tr, fs)
                        t3 = DecisionTreeRegressor(max_depth=3, min_samples_leaf=50, random_state=0).fit(X, y)
                        for t, g in tt:
                            r, rg = ev(t3.predict(XC(g, fs)), g)
                            T3.append(dict(seed=S, coll="internal", setting=setting, pool=pool, fset=fset, task=t, rho=r, regret=rg))
                    st = simple_strats(tr, free)
                    lg = learners(setting)["lgbm"]().fit(*XY(tr, free))
                    for t, g in tt:
                        for nm, f in st.items():
                            r, rg = ev(f(g), g)
                            SM.append(dict(seed=S, setting=setting, pool=pool, strategy=nm, task=t, rho=r, regret=rg))
                        # cascade: shortlist by meta-model / training error, then CV
                        T = g.test_err.values.astype(float); cv = g.cv_err.values.astype(float); m = len(g)
                        for src, sc in (("meta-model", lg.predict(XC(g, free))), ("training error", X_(g, ["train_err"])[:, 0])):
                            o = np.argsort(sc, kind="stable")
                            for k in range(1, m + 1):
                                sh = o[:k]; pick = sh[np.argmin(cv[sh])]
                                CA.append(dict(seed=S, setting=setting, pool=pool, src=src, task=t, k=k, frac=k / m,
                                               regret=100 * (T[pick] - T.min())))
                for fset, fs in (("free", free), ("all", allf)):
                    X, y = XY(ti, fs)
                    t3 = DecisionTreeRegressor(max_depth=3, min_samples_leaf=50, random_state=0).fit(X, y)
                    for t, g in te:
                        r, rg = ev(t3.predict(XC(g, fs)), g)
                        T3.append(dict(seed=S, coll="external", setting=setting, pool=pool, fset=fset, task=t, rho=r, regret=rg))
                    if setting == "cross" and fset == "free":
                        T3.append(dict(seed=S, coll="tree", setting=setting, pool=pool, fset=fset, task=export_text(t3, feature_names=list(fs)), rho=np.nan, regret=np.nan))
                if setting == "cross":
                    X, y = XY(ti, free)
                    lg = learners("cross")["lgbm"]().fit(X, y)
                    contrib = lg.predict(X, pred_contrib=True)[:, :-1]
                    for f, v in zip(free, np.abs(contrib).mean(0)):
                        SH.append(dict(seed=S, measure=f, mean_abs_shap=v))
                    e = X[:, free.index("train_err")]
                    for fset, fs in (("all", allf),):
                        Xa, _ = XY(ti, fs)
                        for j, f in enumerate(fs):
                            x = Xa[:, j]
                            marg = spearmanr(x, y).correlation
                            bx = np.polyfit(e, x, 1); by = np.polyfit(e, y, 1)
                            part = spearmanr(x - np.polyval(bx, e), y - np.polyval(by, e)).correlation if f != "train_err" else np.nan
                            PC.append(dict(seed=S, measure=f, marginal=marg, partial=part))
                print(S, setting, pool, len(free), len(allf), flush=True)
        for nm, L in (("tree3", T3), ("simple", SM), ("shap", SH), ("partial", PC), ("cascade", CA)):
            pd.DataFrame(L).to_csv(f"{OUT}/meta_extra_{nm}_raw.csv", index=False)
        print("SEED DONE", S, flush=True)


def summary():
    T3 = pd.read_csv(f"{OUT}/meta_extra_tree3_raw.csv"); T3 = T3[T3.coll != "tree"]
    T3["grp"] = np.where(T3.setting == "cross", "cross", "within")
    a = T3.groupby(["coll", "grp", "fset", "task"])[["rho", "regret"]].mean().reset_index().groupby(["coll", "grp", "fset"])[["rho", "regret"]].mean()
    a.to_csv(f"{OUT}/meta_extra_tree3.csv"); print(a.round(3))
    SM = pd.read_csv(f"{OUT}/meta_extra_simple_raw.csv"); SM["grp"] = np.where(SM.setting == "cross", "cross", "within")
    b = SM.groupby(["grp", "strategy", "task"])[["rho", "regret"]].mean().reset_index().groupby(["grp", "strategy"])[["rho", "regret"]].mean()
    b.to_csv(f"{OUT}/meta_extra_simple.csv"); print(b.round(3))
    SH = pd.read_csv(f"{OUT}/meta_extra_shap_raw.csv").groupby("measure").mean_abs_shap.mean().sort_values(ascending=False)
    SH.to_csv(f"{OUT}/meta_extra_shap.csv"); print(SH.head(12).round(4))
    PC = pd.read_csv(f"{OUT}/meta_extra_partial_raw.csv").groupby("measure")[["marginal", "partial"]].mean()
    PC.to_csv(f"{OUT}/meta_extra_partial.csv"); print(PC.sort_values("partial", ascending=False).round(3).to_string())
    CA = pd.read_csv(f"{OUT}/meta_extra_cascade_raw.csv"); CA["grp"] = np.where(CA.setting == "cross", "cross", "within")
    CA["fbin"] = pd.cut(CA.frac, [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    c = CA.groupby(["grp", "src", "task", "fbin"], observed=True).regret.mean().reset_index().groupby(["grp", "src", "fbin"], observed=True).regret.mean()
    c.to_csv(f"{OUT}/meta_extra_cascade.csv"); print(c.round(2))


if __name__ == "__main__":
    import sys
    summary() if len(sys.argv) > 1 and sys.argv[1] == "summary" else main()
