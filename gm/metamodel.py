"""Meta-models: predict a model's test-error rank within its task from ALL non-resampling measures.

Learners : ridge (linear), CART regression tree; LightGBM as a non-linear reference.
Features : 'rank'  - within-task rank of each measure in [0,1]          (NaN -> 0.5)
           'ztask' - within-task z-score of signed-log measure value     (NaN -> 0)
           'raw'   - signed-log value, standardised over training rows   (NaN -> train median)
           '+meta' - any of the above plus training-data-only task descriptors (lets the tree learn conditions)
Target   : within-task rank of test error in [0,1].
Protocol : leave-one-dataset-out (all tasks of the held-out dataset are excluded from training);
           hyper-parameters chosen by inner GroupKFold over training datasets.
Baselines: best single measure chosen on training datasets; best single in hindsight; training error; CV.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

from .analyze import load, measure_cols, RESAMPLING, GENERIC, MIN_MODELS, regret

warnings.filterwarnings("ignore")
A = "analysis"
# task descriptors computable from training data only (no test information)
META = ["log_n", "log_n_over_d", "n_classes", "intrinsic_dim", "fisher_f1", "n1_boundary", "linear_train_err",
        "frac_interpolating", "median_train_err", "log_median_params_per_n"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def task_arrays(g, measures, meta_row=None):
    V = slog(g[measures].values.astype(float))
    R = np.full(V.shape, 0.5); Z = np.zeros(V.shape)
    for j in range(V.shape[1]):
        v = V[:, j]; ok = np.isfinite(v)
        if ok.sum() > 1 and np.nanstd(v[ok]) > 0:
            R[ok, j] = (pd.Series(v[ok]).rank().values - 1) / (ok.sum() - 1)
            Z[ok, j] = (v[ok] - v[ok].mean()) / v[ok].std()
    t = g.test_err.values
    y = (pd.Series(t).rank().values - 1) / max(len(t) - 1, 1)
    M = np.tile(meta_row, (len(g), 1)) if meta_row is not None else np.zeros((len(g), 0))
    return dict(raw=V, rank=R, ztask=Z, y=y, t=t, meta=M)


def build(df, measures, tmeta):
    tasks = {}
    for k, g in df.groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        mr = tmeta.loc[k, META].values.astype(float) if k in tmeta.index else np.full(len(META), np.nan)
        d = task_arrays(g, measures, mr)
        d["dataset"] = g.dataset.iloc[0]; d["family"] = g.family.iloc[0]
        d["fam_onehot"] = g.family.iloc[0]
        d["cv"] = g.cv_err.values if "cv_err" in g else None
        tasks[k] = d
    return tasks


def feats(d, rep, with_meta, fam_levels=None):
    X = d[rep]
    if with_meta:
        X = np.hstack([X, d["meta"]])
    if fam_levels is not None:
        X = np.hstack([X, np.tile([d["family"] == f for f in fam_levels], (len(X), 1)).astype(float)])
    return X


def fit_predict(learner, Xtr, ytr, gtr, Xte, rep):
    if rep == "raw" or Xtr.shape[1] and np.isnan(Xtr).any():
        med = np.nanmedian(Xtr, 0); med = np.where(np.isfinite(med), med, 0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, med); Xte = np.where(np.isfinite(Xte), Xte, med)
    if rep == "raw" and learner == "ridge":           # global standardisation (train rows only)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    grid = {"ridge": [0.1, 1, 10, 100, 1000], "tree": [2, 3, 4, 6, 8], "gbm": [2, 4, 8]}[learner]

    def make(h):
        if learner == "ridge":
            return Ridge(alpha=h)
        if learner == "tree":
            return DecisionTreeRegressor(max_depth=h, min_samples_leaf=20, random_state=0)
        return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=h, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1)

    n_g = len(np.unique(gtr))
    best, bh = -np.inf, grid[0]
    for h in grid:                                     # inner grouped CV, scored by mean within-group Spearman
        sc = []
        for a, b in GroupKFold(n_splits=min(5, n_g)).split(Xtr, ytr, gtr):
            p = make(h).fit(Xtr[a], ytr[a]).predict(Xtr[b])
            for gg in np.unique(gtr[b]):
                m = gtr[b] == gg
                if np.std(p[m]) > 0:
                    sc.append(spearmanr(p[m], ytr[b][m]).correlation)
                else:
                    sc.append(0.0)
        s = np.mean(sc)
        if s > best:
            best, bh = s, h
    model = make(bh).fit(Xtr, ytr)
    return model.predict(Xte), model, bh


def lodo(tasks, measures, pool, configs, fam_levels=None):
    rows = []
    keys = list(tasks)
    datasets = sorted({tasks[k]["dataset"] for k in keys})
    j_te = measures.index("train_err")
    for held in datasets:
        tr = [k for k in keys if tasks[k]["dataset"] != held]
        te = [k for k in keys if tasks[k]["dataset"] == held]
        # best single measure chosen on training tasks (a-priori orientation, rank features)
        rho_tr = []
        for j in range(len(measures)):
            r = [spearmanr(tasks[k]["rank"][:, j], tasks[k]["y"]).correlation for k in tr
                 if np.std(tasks[k]["rank"][:, j]) > 0]
            rho_tr.append(np.nanmean(r) if r else -1)
        jbest = int(np.nanargmax(rho_tr))
        preds = {}
        for (learner, rep, wm) in configs:
            Xtr = np.vstack([feats(tasks[k], rep, wm, fam_levels) for k in tr])
            ytr = np.concatenate([tasks[k]["y"] for k in tr])
            gtr = np.concatenate([[i] * len(tasks[k]["y"]) for i, k in enumerate(tr)])
            Xte = np.vstack([feats(tasks[k], rep, wm, fam_levels) for k in te])
            p, _, h = fit_predict(learner, Xtr, ytr, gtr, Xte, rep)
            preds[(learner, rep, wm)] = (p, h)
        off = 0
        for k in te:
            d = tasks[k]; n = len(d["y"]); t = d["t"]
            def rec(name, score, hp=None):
                ok = np.std(score) > 0
                rows.append(dict(pool=pool, task=k, dataset=held, family=d["family"], strategy=name,
                                 rho=spearmanr(score, t).correlation if ok else 0.0,
                                 regret=regret(score, t), hp=hp, chosen_single=measures[jbest]))
            rec("best_single(train-chosen)", d["rank"][:, jbest])
            rec("train_err", d["rank"][:, j_te])
            if d["cv"] is not None and np.isfinite(d["cv"]).all():
                rec("cv_err (reference)", d["cv"])
            for (learner, rep, wm), (p, h) in preds.items():
                rec(f"{learner}|{rep}{'+meta' if wm else ''}", p[off:off + n], h)
            off += n
    return pd.DataFrame(rows)


def main(only=None):
    import sys, os
    only = sys.argv[1] if len(sys.argv) > 1 else None
    df = load()
    tm = pd.read_csv(f"{A}/task_meta.csv").set_index("task")
    meas_all = measure_cols(df)
    configs = [(l, r, False) for l in ["ridge", "tree", "gbm"] for r in ["rank", "ztask", "raw"]] + \
              [(l, "rank", True) for l in ["ridge", "tree", "gbm"]] + [("tree", "ztask", True)]
    out = []
    def want(p):
        return only is None or p in only.split(",")
    for fam, g in df.groupby("family"):
        if not want(fam) or g.dataset.nunique() < 10:          # cnn: 3 datasets, too few for LODO
            continue
        ms = [m for m in meas_all if m not in RESAMPLING and g[m].notna().mean() > 0.8]
        print(fam, len(ms), "measures", flush=True)
        out.append(lodo(build(g, ms, tm), ms, fam, configs))
    # one meta-model trained across all families (generic measures + family indicator)
    gen = [m for m in GENERIC if m not in RESAMPLING]
    fams = sorted(df.family.unique())
    if want("shared"):
      out.append(lodo(build(df, gen, tm), gen, "ALL(within-family, shared model)", configs, fam_levels=fams))
    # cross-family selection: pool every model of a dataset
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    tmx = tm.groupby("dataset")[META].mean()
    tmx.index = tmx.index + "/ALL"
    if want("cross"):
      out.append(lodo(build(dx, gen, tmx), gen, "ALL(cross-family selection)", configs))
    res = pd.concat(out)
    tag = only.replace(",", "_") if only else "all"
    os.makedirs(f"{A}/meta_parts", exist_ok=True)
    res.to_csv(f"{A}/meta_parts/{tag}.csv", index=False)
    s = res.groupby(["pool", "strategy"]).agg(rho=("rho", "mean"), regret=("regret", "mean")).reset_index()
    print(s.pivot(index="strategy", columns="pool", values="rho").round(2).to_string())


if __name__ == "__main__":
    main()
