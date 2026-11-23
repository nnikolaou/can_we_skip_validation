"""v4: marginal vs partial (given training error) within-task Spearman correlation of each generic measure
with test error, cross-family and per family. Supports the SHAP finding that complexity measures that rank
backwards on their own carry the intended signal once training error is held fixed."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from .analyze import load, MIN_MODELS
A = "analysis"
M = ["train_nll", "neg_margin_mean", "aic", "bic", "dof", "rand_label_fit", "flip_rate_s03", "input_sens", "param_count"]

def pr(x, y, z):
    x, y, z = (rankdata(v) for v in (x, y, z))
    rx = x - np.polyval(np.polyfit(z, x, 1), z); ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(rx, ry)[0, 1] if rx.std() > 0 and ry.std() > 0 else np.nan

def main():
    df = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    pools = {"cross-family": df.assign(task=df.dataset + "/ALL")}
    for f in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        pools[f] = df[df.family == f].assign(task=lambda d: d.dataset + "/" + d.family)
    rows = []
    for p, d in pools.items():
        for t, g in d.groupby("task"):
            if len(g) < MIN_MODELS or g.test_err.std() == 0 or g.train_err.std() == 0:
                continue
            for m in M:
                ok = g[m].notna().values
                if ok.sum() < MIN_MODELS or g[m][ok].std() == 0:
                    continue
                h = g[ok]
                rows.append(dict(pool=p, task=t, measure=m, marginal=np.corrcoef(rankdata(h[m]), rankdata(h.test_err))[0, 1],
                                 partial=pr(h[m].values, h.test_err.values, h.train_err.values)))
    r = pd.DataFrame(rows); r.to_csv(f"{A}/partial_given_train.csv", index=False)
    s = r.groupby(["pool", "measure"])[["marginal", "partial"]].mean().reset_index()
    s.to_csv(f"{A}/partial_given_train_summary.csv", index=False)
    print(s.pivot(index="measure", columns="pool", values="partial").round(2).to_string())
    print(s.pivot(index="measure", columns="pool", values="marginal").round(2).to_string())

if __name__ == "__main__":
    main()
