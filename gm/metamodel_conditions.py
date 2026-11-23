"""When do meta-models beat the best single measure / approach CV?"""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.tree import DecisionTreeRegressor, export_text
A = "analysis"
PT = pd.read_csv(f"{A}/metamodel_per_task.csv")
tm = pd.read_csv(f"{A}/task_meta.csv")
dm = pd.read_csv("data_meta.csv")
TRAIN_ONLY = ["log_n", "log_n_over_d", "n_classes", "intrinsic_dim", "fisher_f1", "n1_boundary", "linear_train_err",
              "frac_interpolating", "median_train_err", "log_median_params_per_n"]
EXTRA = ["true_label_noise", "min_test_err", "test_err_spread"]   # descriptive only (test data / synthetic only)


def partial(d, x, y, grp="family"):
    d = d[[x, y, grp]].dropna()
    if len(d) < 15 or d[x].nunique() < 3:
        return np.nan, np.nan, len(d)
    codes = pd.factorize(d[grp])[0]
    dm_ = lambda r: r - (np.bincount(codes, r) / np.bincount(codes))[codes]
    rx, ry = dm_(rankdata(d[x])), dm_(rankdata(d[y]))
    if rx.std() == 0:
        return np.nan, np.nan, len(d)
    r = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.RandomState(0); idx = [np.where(codes == c)[0] for c in np.unique(codes)]
    null = []
    for _ in range(1000):
        p = ry.copy()
        for ix in idx: p[ix] = ry[rng.permutation(ix)]
        null.append(np.corrcoef(rx, p)[0, 1])
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / 1001, len(d)


wf = PT[~PT.pool.str.startswith("ALL")].merge(tm, on="task")
wf["family"] = wf.pool
rows = []
for s, g in wf.groupby("strategy"):
    for f in TRAIN_ONLY + EXTRA:
        for y in ["gain", "shortfall"]:
            r, p, n = partial(g, f, y)
            rows.append(dict(strategy=s, feature=f, target=y, partial_rho=r, p=p, n=n))
C = pd.DataFrame(rows).dropna()
C.to_csv(f"{A}/metamodel_conditions.csv", index=False)
pd.set_option("display.width", 200)
print(C[C.strategy.isin(["ridge|ztask", "tree|rank"])].sort_values("p").head(30).round(3).to_string(index=False))

# regimes
reg = {"all": lambda d: d.family.notna(), "noise<=5%": lambda d: d.true_label_noise <= .05,
       "noise>=20%": lambda d: d.true_label_noise >= .2, "interp<25%": lambda d: d.frac_interpolating < .25,
       "interp>=50%": lambda d: d.frac_interpolating >= .5, "n<=500": lambda d: d.n <= 500, "n>=1500": lambda d: d.n >= 1500,
       "real": lambda d: d.source == "real", "synthetic": lambda d: d.source == "synthetic"}
R = []
for name, c in reg.items():
    g = wf[c(wf)]
    for s, h in g.groupby("strategy"):
        R.append(dict(regime=name, strategy=s, gain=h.gain.mean(), shortfall=h.shortfall.mean(),
                      frac_beats_best=np.mean(h.gain > 0), frac_within05_cv=np.mean(h.shortfall <= .05), n=len(h)))
R = pd.DataFrame(R); R.to_csv(f"{A}/metamodel_regimes.csv", index=False)
print(R[R.strategy.isin(["ridge|ztask", "tree|rank", "gbm|rank"])].round(2).to_string(index=False))

# interpretable: shallow tree on training-only descriptors + family predicting shortfall to CV (tree|rank, ridge|ztask avg)
g = wf[wf.strategy.isin(["ridge|ztask", "tree|rank"])].groupby("task").agg(
    shortfall=("shortfall", "mean"), gain=("gain", "mean"), family=("family", "first")).reset_index().merge(tm.drop(columns="family"), on="task")
X = pd.concat([g[TRAIN_ONLY].fillna(g[TRAIN_ONLY].median()), pd.get_dummies(g.family, prefix="fam").astype(float)], axis=1)
for y in ["shortfall", "gain"]:
    t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=15, random_state=0).fit(X, g[y])
    print(f"--- tree on task descriptors -> {y} (meta = mean of ridge|ztask, tree|rank)")
    print(export_text(t, feature_names=list(X.columns), decimals=2))

# cross-family selection pool: per-dataset gains vs descriptors (plain Spearman, 25 datasets)
from scipy.stats import spearmanr
cx = PT[PT.pool.str.startswith("ALL(cross")].copy(); cx["dataset"] = cx.task.str.replace("/ALL", "")
cx = cx.merge(dm, on="dataset")
tmd = tm.groupby("dataset")[["frac_interpolating", "median_train_err"]].mean().reset_index()
cx = cx.merge(tmd, on="dataset")
out = []
for st, h in cx.groupby("strategy"):
    for f in ["log_n", "log_n_over_d", "n_classes", "fisher_f1", "n1_boundary", "linear_train_err", "intrinsic_dim",
              "frac_interpolating", "median_train_err", "true_label_noise"]:
        for y in ["gain", "shortfall"]:
            d = h[[f, y]].dropna()
            r, p = spearmanr(d[f], d[y])
            out.append(dict(strategy=st, feature=f, target=y, rho=r, p=p, n=len(d)))
O = pd.DataFrame(out); O.to_csv(f"{A}/metamodel_conditions_cross.csv", index=False)
print(O[O.strategy.isin(["tree|rank", "ridge|ztask"])].sort_values("p").head(12).round(3).to_string(index=False))
print(cx[cx.strategy=="tree|rank"][["dataset","rho","gain","shortfall"]].round(2).sort_values("shortfall").to_string(index=False))
