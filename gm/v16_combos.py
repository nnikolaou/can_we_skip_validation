"""v16 combinations: expressed information V with fit statistics and with validation.
score = rank(base) + lambda * rank(V), lambda chosen leave-one-dataset-out on the internal data (max mean rho), applied
unchanged to external / noise data; also CV near-ties broken by V, and LightGBM meta-models with and without V.
Output: analysis/v16_combos.csv, v16_combos_tests.csv, v16_meta.csv"""
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon
from .v16_analysis import data, regret
from .v7_analysis import rk
from .analyze import GENERIC, RESAMPLING

A = "analysis"
try:
    NMAP = pd.read_csv("data_meta.csv").set_index("dataset").n.to_dict()
except Exception:
    NMAP = {}
GRID = (-1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 4)
BASES = ["train_err", "train_nll", "neg_margin_mean", "cv_err", "cv2_v16", "holdout20"]
VS = ["v2s", "v2r2s", "lf"]


def settings(df):
    """(name, list of (key, coll, dataset, frame))"""
    out = {}
    W = [(k, k[0], g.dataset.iloc[0], g) for k, g in df[df.coll.isin(["internal", "external", "noise"])].groupby(["coll", "task"])]
    out["within"] = W
    out["within-noninterp"] = [(k, c, d, g[g.train_err > 0]) for k, c, d, g in W if (g.train_err > 0).sum() >= 4 and (g.train_err == 0).sum() >= 4]
    out["within-interp"] = [(k, c, d, g[g.train_err == 0]) for k, c, d, g in W if (g.train_err > 0).sum() >= 4 and (g.train_err == 0).sum() >= 4]
    X = []
    for k, g in df[df.coll.isin(["internal", "external"])].groupby(["coll", "dataset"]):
        X.append((k, k[0], k[1], g.assign(lf=g.lf_x)))
    out["cross"] = X
    XI = []
    for k, g in df[df.coll.isin(["internal", "external", "noise"])].groupby(["coll", "dataset"]):
        h = g[g.train_err == 0]
        if len(h) >= 4 and h.family.nunique() >= 2:
            XI.append((k, k[0], k[1], h))
    out["cross-interp"] = XI
    return out


def combos(df):
    rows = []
    for sname, tasks in settings(df).items():
        tasks = [t for t in tasks if len(t[3]) >= 4 and t[3].test_err.std() > 0]
        for base in BASES:
            for v in VS:
                per = []
                for k, coll, ds, g in tasks:
                    if base not in g or v not in g or g[base].notna().mean() < 0.9 or g[v].notna().mean() < 0.9:
                        continue
                    T = g.test_err.values; rb = np.nan_to_num(rk(g[base]), nan=0.5); rv = np.nan_to_num(rk(g[v]), nan=0.5)
                    res = {}
                    for lam in GRID:
                        sc = rb + lam * rv
                        res[lam] = (spearmanr(sc, T).correlation if np.std(sc) > 0 else 0.0, regret(sc, T))
                    # CV-style near-tie breaking: among candidates within one binomial s.e. of the best base value, lowest V
                    tb = np.nan
                    if base in ("cv_err", "cv2_v16", "holdout20"):
                        b = g[base].values; n = NMAP.get(ds, NMAP.get(str(ds).split("_noise")[0], 500))
                        se = np.sqrt(max(b.min(), 1e-3) * (1 - b.min()) / (0.2 * n if base == "holdout20" else n))
                        near = b <= b.min() + se
                        vv = np.where(near, g[v].values, np.inf); tb = regret(vv, T)
                    per.append(dict(coll=coll, ds=ds, res=res, tb=tb))
                if len(per) < 8:
                    continue
                P = pd.DataFrame(per); I = P[P.coll == "internal"]
                for _, r in P.iterrows():
                    tr = I[I.ds != r.ds]
                    lam = max(GRID, key=lambda l: np.nanmean([x[l][0] for x in tr.res])) if len(tr) else 0
                    rows.append(dict(setting=sname, base=base, v=v, coll=r.coll, ds=r.ds, lam=lam, rho=r.res[lam][0], reg=r.res[lam][1],
                                     rho0=r.res[0][0], reg0=r.res[0][1], tb=r.tb))
    R = pd.DataFrame(rows)
    S = R.groupby(["setting", "base", "v", "coll"]).agg(n=("rho", "size"), lam=("lam", lambda x: x.mode().iat[0]), rho=("rho", "mean"),
                                                       rho0=("rho0", "mean"), reg=("reg", "mean"), reg0=("reg0", "mean"), tb=("tb", "mean")).reset_index()
    p1, p2, p3 = [], [], []
    for _, s in S.iterrows():
        g = R[(R.setting == s.setting) & (R.base == s.base) & (R.v == s.v) & (R.coll == s.coll)]
        d1, d2, d3 = g.rho - g.rho0, g.reg - g.reg0, g.tb - g.reg0
        p1.append(wilcoxon(d1).pvalue if d1.abs().sum() > 0 and len(g) >= 5 else np.nan)
        p2.append(wilcoxon(d2).pvalue if d2.abs().sum() > 0 and len(g) >= 5 else np.nan)
        p3.append(wilcoxon(d3.dropna()).pvalue if d3.dropna().abs().sum() > 0 and d3.notna().sum() >= 5 else np.nan)
    S["p_rho"], S["p_reg"], S["p_tb"] = p1, p2, p3
    S.to_csv(f"{A}/v16_combos.csv", index=False)
    return S


def meta(df):
    GEN = [m for m in GENERIC if m not in RESAMPLING]
    out = []
    for sname, tasks in settings(df).items():
        if sname not in ("within", "within-noninterp", "cross"):
            continue
        tasks = [t for t in tasks if t[1] in ("internal", "external") and len(t[3]) >= 4 and t[3].test_err.std() > 0]
        def X_(g, fs):
            return np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in fs])
        for lab, fs in (("generic", GEN), ("generic + V2", GEN + ["v2s", "v2r2s"]), ("generic + V2 + consensus", GEN + ["v2s", "v2r2s", "lf"])):
            def fit(tr):
                X = np.vstack([X_(g, fs) for *_, g in tr]); y = np.concatenate([rk(g.test_err) for *_, g in tr])
                return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if sname == "cross" else 4, min_child_samples=20,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=0).fit(X, y)
            res = []
            for ds in sorted({t[2] for t in tasks if t[1] == "internal"}):
                mdl = fit([t for t in tasks if t[1] == "internal" and t[2] != ds])
                for t in tasks:
                    if t[1] == "internal" and t[2] == ds:
                        p = mdl.predict(X_(t[3], fs)); res.append(dict(coll="internal", ds=ds, rho=spearmanr(p, t[3].test_err).correlation, reg=regret(p, t[3].test_err.values)))
            mdl = fit([t for t in tasks if t[1] == "internal"])
            for t in tasks:
                if t[1] == "external":
                    p = mdl.predict(X_(t[3], fs)); res.append(dict(coll="external", ds=t[2], rho=spearmanr(p, t[3].test_err).correlation, reg=regret(p, t[3].test_err.values)))
            for coll, g in pd.DataFrame(res).groupby("coll"):
                out.append(dict(setting=sname, features=lab, coll=coll, rho=g.rho.mean(), reg=g.reg.mean(), n=len(g)))
    M = pd.DataFrame(out); M.to_csv(f"{A}/v16_meta.csv", index=False)
    return M


def main():
    df = data()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(combos(df).round(3).to_string()); print(meta(df).round(3).to_string())


if __name__ == "__main__":
    main()
