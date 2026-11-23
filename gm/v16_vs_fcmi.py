"""V (expressed information) vs f-CMI head-to-head on the same candidates -> analysis/v16_vs_fcmi{,_tests,_corr,_cost}.csv"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from .v16_analysis import data as data16, regret
from .v15_analysis import data as data15
from .v16_combos import settings
from .v7_analysis import rk

F = ["fcmi", "fcmi_bound", "fcmi_bound_err", "fcmi_heldout_err"]
V = ["v2s", "v2r2s", "v2trs", "v2", "v2r2"]
M = F + V + ["trerr+v2r2s", "trerr+v2trs", "cv2_v16", "cv_err", "holdout20"]
PAIRS = [("v2r2s", "fcmi"), ("v2s", "fcmi"), ("v2trs", "fcmi"), ("v2r2s", "fcmi_bound_err"), ("trerr+v2r2s", "fcmi_bound_err"),
         ("trerr+v2trs", "fcmi_bound_err"), ("cv2_v16", "fcmi_heldout_err")]


def main():
    a = data16(); b = data15()
    b = b[b.coll.isin(["internal", "external"])][["dataset", "family", "config_id", "coll"] + F + ["t_fcmi_v15"]]
    df = a[a.coll.isin(["internal", "external"])].merge(b, on=["dataset", "family", "config_id", "coll"], how="inner")
    df["t_cv"] = df.get("t_cv", np.nan)
    rows, cor = [], []
    for s, tasks in settings(df).items():
        for k, coll, ds, g in tasks:
            if len(g) < 4 or g.test_err.std() == 0 or g.fcmi.notna().mean() < 0.9:
                continue
            g = g.copy()
            g["trerr+v2r2s"] = rk(g.train_err) + rk(g.v2r2s); g["trerr+v2trs"] = rk(g.train_err) + rk(g.v2trs)
            r = dict(setting=s, coll=coll, ds=ds, n=len(g))
            for m in M:
                if m in g and g[m].notna().mean() >= 0.9:
                    x = g[m].fillna(g[m].median()).values
                    r["rho_" + m] = spearmanr(x, g.test_err).correlation if np.std(x) > 0 else 0.0
                    r["reg_" + m] = regret(x, g.test_err.values)
            rows.append(r)
            if g.v2.std() > 0 and g.fcmi.std() > 0:
                cor.append(dict(setting=s, coll=coll, r_v2_fcmi=spearmanr(g.v2, g.fcmi).correlation, r_v2tr_fcmi=spearmanr(g.v2tr, g.fcmi).correlation,
                                r_cv2_fcmiheld=spearmanr(g.cv2_v16, g.fcmi_heldout_err).correlation))
    R = pd.DataFrame(rows)
    S = R.groupby(["setting", "coll"]).mean(numeric_only=True).reset_index().assign(n_tasks=R.groupby(["setting", "coll"]).size().values)
    S.to_csv("analysis/v16_vs_fcmi.csv", index=False)
    T = []
    for (s, coll), g in R.groupby(["setting", "coll"]):
        for a_, b_ in PAIRS:
            for met in ("rho", "reg"):
                x, y = g.get(f"{met}_{a_}"), g.get(f"{met}_{b_}")
                if x is None or y is None: continue
                d = (x - y).dropna()
                T.append(dict(setting=s, coll=coll, a=a_, b=b_, metric=met, a_mean=x.mean(), b_mean=y.mean(), n=len(d),
                              p=wilcoxon(d).pvalue if len(d) >= 5 and d.abs().sum() > 0 else np.nan))
    pd.DataFrame(T).to_csv("analysis/v16_vs_fcmi_tests.csv", index=False)
    pd.DataFrame(cor).groupby(["setting", "coll"]).median().reset_index().to_csv("analysis/v16_vs_fcmi_corr.csv", index=False)
    c = df[["family", "t_fcmi_v15", "t_v2", "t_v2r2", "t_v2tr"]].dropna()
    C = pd.DataFrame({f: [np.median(c.t_fcmi_v15 / c[f])] for f in ("t_v2", "t_v2r2", "t_v2tr")})
    C = pd.concat([C.assign(family="ALL")] + [pd.DataFrame({f: [np.median(g.t_fcmi_v15 / g[f])] for f in ("t_v2", "t_v2r2", "t_v2tr")}).assign(family=fam)
                                             for fam, g in c.groupby("family")])
    C.to_csv("analysis/v16_vs_fcmi_cost.csv", index=False)


if __name__ == "__main__":
    main()
