"""v14 (part A): do measures behave differently for under- and over-parameterised candidates? Re-analysis, no new training.

Two candidate-level definitions of the regime:
  interp   the candidate interpolates its training data (training error = 0) or not
  pn       parameters per training example >= 1 or < 1 (only for families whose parameter count is a genuine count of
           fitted parameters: decision tree, random forest, gradient boosting (leaves x classes) and MLP (weights));
           the other families' 'parameter counts' (k-NN, kernel ridge, SVM) scale with n by construction
For every within-family task that has at least MIN candidates on each side, the measures are evaluated (Spearman rho with
test error, selection regret) separately inside each side, and on the whole task. Also reported: the gap-variance share
s_G^2/(s_G^2+s_E^2) inside each side (Section 6 of the paper), and task-level splits by the fraction of over-parameterised
candidates. Internal and external collections pooled (the regime question is descriptive).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .v9_analysis import build

A = "analysis"
MIN = 4
MEAS = ["cv_err", "holdout20", "shortcut", "meta", "train_err", "train_nll", "neg_margin_mean", "aic", "bic", "dof", "param_count",
        "flip_rate_s03", "input_sens", "rand_label_fit", "gdf"]
NNM = ["sum_fro", "log_prod_spec", "log_spec_complexity_over_margin", "log_path_over_margin", "log_pacbayes_mag_flat",
       "log_sharpness", "hess_trace", "dist_init"]
PN_FAMS = ["tree", "rf", "gbm", "mlp"]


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    if not np.isfinite(s).any():
        return np.nan
    sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min())


def evaluate(g, meas):
    T = g.test_err.values
    out = {"m": len(g)}
    E = g.train_err.values; G = T - E
    sE, sG = E.std(ddof=1), G.std(ddof=1)
    out["share"] = sG ** 2 / (sG ** 2 + sE ** 2) if (sG + sE) > 0 else np.nan
    for m in meas:
        if m in g and g[m].notna().mean() >= 0.9 and g[m].std() > 0 and np.std(T) > 0:
            out[f"rho:{m}"] = spearmanr(g[m], T, nan_policy="omit").correlation
            out[f"reg:{m}"] = regret(g[m].values, T)
    return out


def main():
    df = build()
    S = pd.read_csv(f"{A}/v9_ltr_scores.csv"); S = S[(S.kind == "reg") & (S.setting == "within")].set_index("idx")
    df["meta"] = S.s.reindex(df.index)
    df["interp"] = (df.train_err == 0)
    df["pn"] = df.param_count / df.n_train
    df["over"] = np.where(df.family.isin(PN_FAMS), df.pn >= 1, np.nan)
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        meas = MEAS + (NNM if fam == "mlp" else [])
        base = dict(dataset=ds, family=fam, coll=g.coll.iloc[0], n=g.n_train.iloc[0],
                    frac_interp=g.interp.mean(), frac_over=g.over.astype(float).mean() if fam in PN_FAMS else np.nan)
        rows.append({**base, "split": "all", "side": "all", **evaluate(g, meas)})
        for split, col in (("interp", "interp"), ("pn", "over")):
            if split == "pn" and fam not in PN_FAMS:
                continue
            a, b = g[g[col] == True], g[g[col] == False]
            if len(a) >= MIN and len(b) >= MIN:
                for side, h in (("over", a), ("under", b)):
                    if h.test_err.std() > 0:
                        rows.append({**base, "split": split, "side": side, **evaluate(h, meas)})
    R = pd.DataFrame(rows); R.to_csv(f"{A}/regime_tasks.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    cols = [c for c in R if c.startswith("rho:")] + [c for c in R if c.startswith("reg:")]
    # paired comparison over/under within the same task
    summ, tests = [], []
    for split in ("interp", "pn"):
        X = R[R.split == split]
        for fam in ["ALL"] + sorted(X.family.unique()):
            Y = X if fam == "ALL" else X[X.family == fam]
            o = Y[Y.side == "over"].set_index(["dataset", "family"]); u = Y[Y.side == "under"].set_index(["dataset", "family"])
            j = o.join(u, lsuffix="_o", rsuffix="_u", how="inner")
            if len(j) < 3:
                continue
            r = dict(split=split, family=fam, tasks=len(j), share_over=j.share_o.mean(), share_under=j.share_u.mean())
            for c in cols:
                if c + "_o" in j and j[c + "_o"].notna().sum() >= 3:
                    x = j[[c + "_o", c + "_u"]].dropna()
                    r[c + "|over"] = x[c + "_o"].mean(); r[c + "|under"] = x[c + "_u"].mean()
                    if len(x) >= 6:
                        d = x[c + "_o"] - x[c + "_u"]
                        tests.append(dict(split=split, family=fam, measure=c, n=len(x), over=x[c + "_o"].mean(), under=x[c + "_u"].mean(),
                                          diff=d.mean(), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
            summ.append(r)
    Sm = pd.DataFrame(summ); Sm.to_csv(f"{A}/regime_summary.csv", index=False)
    W = pd.DataFrame(tests); W.to_csv(f"{A}/regime_tests.csv", index=False)
    show = ["tasks", "share_over", "share_under"] + [f"rho:{m}|{s}" for m in MEAS for s in ("over", "under")]
    print(Sm[Sm.family == "ALL"].set_index("split")[[c for c in show if c in Sm]].T.round(3).to_string())
    print(W[(W.family == "ALL")].round(3).to_string())
    # task-level: tasks by fraction of over-parameterised candidates (pn families) and by fraction interpolating
    A_ = R[R.side == "all"].copy()
    A_["over_bin"] = pd.cut(A_.frac_over, [-0.01, 0.0, 0.999, 1.0], labels=["all under", "mixed", "all over"])
    A_["interp_bin"] = pd.cut(A_.frac_interp, [-0.01, 0.0, 0.5, 1.0], labels=["none", "<=half", ">half"])
    t1 = A_.groupby("over_bin")[["share"] + [f"rho:{m}" for m in MEAS] + [f"reg:{m}" for m in MEAS]].mean().T.round(3)
    t1.loc["tasks"] = A_.groupby("over_bin").size()
    t2 = A_.groupby("interp_bin")[["share"] + [f"rho:{m}" for m in MEAS] + [f"reg:{m}" for m in MEAS]].mean().T.round(3)
    t2.loc["tasks"] = A_.groupby("interp_bin").size()
    t1.to_csv(f"{A}/regime_tasklevel_pn.csv"); t2.to_csv(f"{A}/regime_tasklevel_interp.csv")
    print(t1.to_string()); print(t2.to_string())
    # MLP deep measures
    M = Sm[(Sm.family == "mlp")]
    print(M[[c for c in M if any(k in c for k in NNM) and "rho" in c] + ["split", "tasks"]].T.round(3).to_string())


if __name__ == "__main__":
    main()
