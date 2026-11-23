"""Tuned measures vs the fit statistics they collapse towards: per pooled within-family tasks, mean rho of the
LODO-tuned measure, training error, training NLL and 5-fold CV on the same tasks."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from .v8_analysis import data, GRIDS
from .analyze import MIN_MODELS

A = "analysis"


def main():
    df = data()
    for c in (0.125, 0.25, 0.5, 1, 2, 4, 8):
        df[f"gic_c{c}"] = df.train_nll + c * df.dof / df.n_train
        df[f"gicg_c{c}"] = df.train_nll + c * df.gdf / df.n_train
    rows = []
    for gname, (grid, default) in GRIDS.items():
        cols = [c for c in grid if c in df and df[c].notna().any()]
        if default not in cols:
            continue
        for fam, d in df.groupby("family"):
            T = []
            for (ds, coll), g in d.groupby(["dataset", "coll"]):
                if len(g) < MIN_MODELS or g.test_err.std() == 0:
                    continue
                r = {c: (spearmanr(g[c], g.test_err, nan_policy="omit").correlation if g[c].notna().sum() >= MIN_MODELS and g[c].std() > 0 else np.nan) for c in cols + ["train_err", "train_nll", "cv_err"]}
                T.append(dict(dataset=ds, coll=coll, **r))
            P = pd.DataFrame(T)
            if P.empty or P[default].notna().sum() < 5:
                continue
            I = P[P.coll == "internal"]
            for i, r in P.iterrows():
                tr = I[I.dataset != r.dataset]; best = tr[cols].mean().idxmax()
                rows.append(dict(grid=gname, family=fam, coll=r.coll, tuned=r[best], default=r[default], train_err=r.train_err,
                                 train_nll=r.train_nll, cv=r.cv_err))
    R = pd.DataFrame(rows)
    out = []
    for (g, coll), x in R.groupby(["grid", "coll"]):
        def p(a, b):
            d = (x[a] - x[b]).dropna(); return wilcoxon(d).pvalue if len(d) > 5 and d.abs().sum() > 0 else np.nan
        out.append(dict(grid=g, coll=coll, n=len(x), default=x.default.mean(), tuned=x.tuned.mean(), train_err=x.train_err.mean(),
                        train_nll=x.train_nll.mean(), cv=x.cv.mean(), p_tuned_vs_train_err=p("tuned", "train_err"),
                        p_tuned_vs_train_nll=p("tuned", "train_nll")))
    O = pd.DataFrame(out); O.to_csv(f"{A}/v8_tuning_vs_fit.csv", index=False); print(O.round(3).to_string())


if __name__ == "__main__":
    main()
