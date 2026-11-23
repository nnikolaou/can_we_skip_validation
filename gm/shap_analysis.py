"""v4 (1): which measures do the learned combinations rely on?

Meta-models as in the enlarged leave-one-dataset-out (LODO) study (v1 + PMLB, 49 datasets): within-task ranks of
all non-resampling measures -> within-task rank of test error. For each pool (cross-family selection and each
family) we refit, per held-out dataset, LightGBM and a CART tree (rank features) and ridge (ztask features) with
the hyper-parameter most often chosen by the inner CV of the main study, and compute SHAP values on the
HELD-OUT rows only (TreeSHAP via LightGBM pred_contrib / shap.TreeExplainer; exact linear SHAP for ridge).

Outputs (analysis/):
  shap_importance.csv   pool, learner, measure, group, share of mean|SHAP|, direction (Spearman of feature rank vs SHAP)
  shap_groups.csv       the same aggregated by measure group
  shap_ablation.csv     LODO rho when a group is dropped / used alone (LightGBM; cross-family and per family)
  shap_interactions.csv top SHAP interaction pairs, cross-family LightGBM fitted on all datasets
  shap_regime.csv       mean|SHAP| share by measure group in tasks where the gap dominates (share>0.5) vs not
  shap_check.csv        LODO rho of the fixed-hyper-parameter refits (sanity check against the main results)
"""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from .analyze import load, measure_cols, GENERIC, RESAMPLING, MIN_MODELS
from .metamodel import task_arrays
from .v2_analysis import RESAMPLING_V2

warnings.filterwarnings("ignore")
A = "analysis"
HP = {"cross-family": (8, 6, 100), "gbm": (2, 4, 1000), "knn": (8, 6, 1), "krr": (4, 4, 1), "logreg": (2, 4, 10),
      "mlp": (2, 3, 10), "rf": (2, 3, 10), "svm": (8, 2, 100), "tree": (2, 3, 1000)}   # (num_leaves, depth, alpha)


def group_of(m):
    if m in ("train_err", "train_nll", "neg_margin10", "neg_margin_mean", "sotl", "steps_to_ce01"):
        return "fit / margin"
    if m in ("aic", "aicc", "bic", "tic"):
        return "information criteria"
    if m in ("neg_logml", "neg_laplace_logml"):
        return "evidence"
    if m.startswith("flip_rate") or m in ("input_sens", "jacobian_norm"):
        return "input stability"
    if any(s in m for s in ("pacbayes", "sharpness", "hess", "eff_dim", "fisher_rao", "grad_var", "gsnr")):
        return "flatness / sharpness"
    if any(s in m for s in ("fro", "spec", "path", "dist_init", "radius", "stable_rank", "ww_alpha", "rep_dbi")):
        return "norms / spectra"
    return "capacity"   # dof, param_count, rand_label_fit, sv_frac, n_free_sv, n_leaves, depth, ...


def pools():
    df = pd.concat([load("results"), load("results_pmlb")], ignore_index=True)
    gen = [m for m in GENERIC if m not in RESAMPLING]
    out = {"cross-family": (df.assign(task=df.dataset + "/ALL", family="ALL"), gen)}
    for f in sorted(df.family.unique()):
        if f == "cnn":
            continue
        g = df[df.family == f]
        ms = [m for m in measure_cols(g) if m not in RESAMPLING_V2 and not m.startswith("t_")
              and m not in ("seed", "test_err_shift", "test_nll") and g[m].notna().mean() > 0.8]
        out[f] = (g, ms)
    return out


def tasks_of(df, ms):
    T = {}
    for k, g in df.groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        d = task_arrays(g, ms); d["dataset"] = g.dataset.iloc[0]; d["family"] = g.family.iloc[0]; T[k] = d
    return T


def lgbm(nl):
    return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=nl, min_child_samples=20, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=0)


def lodo_shap(T, ms, hp, learners=("gbm", "tree", "ridge"), cols=None):
    """Returns per-row SHAP arrays (held-out rows), and per-task rho."""
    import shap
    cols = list(range(len(ms))) if cols is None else cols
    keys = list(T); dsets = sorted({T[k]["dataset"] for k in keys})
    S = {l: [] for l in learners}; F = []; info = []; rhos = []
    for d in dsets:
        tr = [k for k in keys if T[k]["dataset"] != d]; te = [k for k in keys if T[k]["dataset"] == d]
        ytr = np.concatenate([T[k]["y"] for k in tr])
        Xr = np.vstack([T[k]["rank"] for k in tr])[:, cols]; Xr_te = np.vstack([T[k]["rank"] for k in te])[:, cols]
        Xz = np.vstack([T[k]["ztask"] for k in tr])[:, cols]; Xz_te = np.vstack([T[k]["ztask"] for k in te])[:, cols]
        F.append(Xr_te)
        for k in te:
            info += [(k, T[k]["family"])] * len(T[k]["y"])
        preds = {}
        for l in learners:
            if l == "gbm":
                m = lgbm(hp[0]).fit(Xr, ytr); c = m.predict(Xr_te, pred_contrib=True)[:, :-1]; preds[l] = m.predict(Xr_te)
            elif l == "tree":
                m = DecisionTreeRegressor(max_depth=hp[1], min_samples_leaf=20, random_state=0).fit(Xr, ytr)
                c = shap.TreeExplainer(m).shap_values(Xr_te); preds[l] = m.predict(Xr_te)
            else:
                m = Ridge(alpha=hp[2]).fit(Xz, ytr); c = m.coef_ * (Xz_te - Xz.mean(0)); preds[l] = m.predict(Xz_te)
            S[l].append(c)
        off = 0
        for k in te:
            n = len(T[k]["y"])
            for l in learners:
                p = preds[l][off:off + n]
                rhos.append(dict(task=k, learner=l, rho=spearmanr(p, T[k]["t"]).correlation if np.std(p) > 0 else 0.0))
            off += n
    return {l: np.vstack(v) for l, v in S.items()}, np.vstack(F), pd.DataFrame(info, columns=["task", "family"]), pd.DataFrame(rhos)


def importance(S, F, ms, pool, learner):
    a = np.abs(S).mean(0); share = a / a.sum()
    rows = []
    for j, m in enumerate(ms):
        dirn = spearmanr(F[:, j], S[:, j]).correlation if np.std(F[:, j]) > 0 and np.std(S[:, j]) > 0 else np.nan
        rows.append(dict(pool=pool, learner=learner, measure=m, group=group_of(m), mean_abs_shap=a[j], share=share[j],
                         direction=dirn))
    return rows


def main():
    P = pools(); imp, chk, abl, reg = [], [], [], []
    dec = pd.read_csv(f"{A}/decomposition_all.csv").drop_duplicates(["dataset", "family"]).set_index(["dataset", "family"]).gap_share
    for pool, (df, ms) in P.items():
        T = tasks_of(df, ms); hp = HP[pool]
        S, F, info, rh = lodo_shap(T, ms, hp)
        for l in S:
            imp += importance(S[l], F, ms, pool, l)
        chk.append(rh.groupby("learner").rho.mean().rename(pool))
        # regime split (within-family pools only: the gap share is defined per dataset x family)
        if pool != "cross-family":
            gs = np.array([dec.get((k.split("/")[0], f), np.nan) for k, f in zip(info.task, info.family)])
            a = np.abs(S["gbm"]); grp = np.array([group_of(m) for m in ms])
            for lab, mask in (("gap dominates (share>0.5)", gs > 0.5), ("training error dominates", gs <= 0.5)):
                if mask.sum() < 50:
                    continue
                tot = a[mask].mean(0); tot = tot / tot.sum()
                for gname in np.unique(grp):
                    reg.append(dict(pool=pool, regime=lab, group=gname, share=tot[grp == gname].sum(), rows=int(mask.sum())))
        # group ablation (LightGBM): drop each group / keep only that group
        groups = sorted({group_of(m) for m in ms})
        base = rh[rh.learner == "gbm"].rho.mean()
        for gname in groups:
            keep = [j for j, m in enumerate(ms) if group_of(m) != gname]
            only = [j for j, m in enumerate(ms) if group_of(m) == gname]
            r_drop = lodo_shap(T, ms, hp, ("gbm",), keep)[3].rho.mean() if keep else np.nan
            r_only = lodo_shap(T, ms, hp, ("gbm",), only)[3].rho.mean() if only else np.nan
            abl.append(dict(pool=pool, group=gname, n_measures=len(only), rho_full=base, rho_without=r_drop,
                            delta_without=r_drop - base, rho_only=r_only))
        print(pool, "done", flush=True)
    imp = pd.DataFrame(imp); imp.to_csv(f"{A}/shap_importance.csv", index=False)
    imp.groupby(["pool", "learner", "group"]).share.sum().reset_index().to_csv(f"{A}/shap_groups.csv", index=False)
    pd.DataFrame(abl).to_csv(f"{A}/shap_ablation.csv", index=False)
    pd.DataFrame(reg).to_csv(f"{A}/shap_regime.csv", index=False)
    pd.concat(chk, axis=1).T.to_csv(f"{A}/shap_check.csv")
    interactions(P["cross-family"])


def interactions(pool, n=3000):
    import shap
    df, ms = pool; T = tasks_of(df, ms)
    X = np.vstack([T[k]["rank"] for k in T]); y = np.concatenate([T[k]["y"] for k in T])
    m = lgbm(HP["cross-family"][0]).fit(X, y)
    idx = np.random.RandomState(0).choice(len(X), min(n, len(X)), replace=False)
    I = np.abs(shap.TreeExplainer(m).shap_interaction_values(X[idx])).mean(0)
    rows = [dict(a=ms[i], b=ms[j], mean_abs_interaction=2 * I[i, j], main_a=I[i, i], main_b=I[j, j])
            for i in range(len(ms)) for j in range(i + 1, len(ms))]
    pd.DataFrame(rows).sort_values("mean_abs_interaction", ascending=False).to_csv(f"{A}/shap_interactions.csv", index=False)


if __name__ == "__main__":
    main()
    imp = pd.read_csv(f"{A}/shap_importance.csv")
    for pool in imp.pool.unique():
        x = imp[(imp.pool == pool) & (imp.learner == "gbm")].sort_values("share", ascending=False).head(6)
        print(pool, " | ".join(f"{r.measure} {r.share:.2f} ({r.direction:+.2f})" for r in x.itertuples()))
    print(pd.read_csv(f"{A}/shap_check.csv").round(2).to_string())
    print(pd.read_csv(f"{A}/shap_ablation.csv").round(3).to_string())
    print(pd.read_csv(f"{A}/shap_interactions.csv").head(8).round(4).to_string())
