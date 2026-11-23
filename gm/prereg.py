"""v6 item 4: pre-registered external validation.

Step 1 (`python -m gm.prereg freeze`, run BEFORE any model is trained on the external datasets):
  fit on the original + PMLB collections and save, with SHA-256 hashes, (a) the printable 3-feature rule per pool,
  (b) LightGBM meta-models on the ranks of the generic non-resampling measures per pool, (c) the validation-free
  regime detector; write analysis/prereg/PREREGISTRATION.md with the dataset list, protocol and hypotheses.
Step 2 (`python -m gm.prereg evaluate`, after `gm.run --collection external --mode full`): apply the frozen artefacts
  unchanged to the 18 external PMLB datasets and test every hypothesis.
"""
import datetime, glob, hashlib, json, os, sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
import lightgbm as lgb

from .analyze import GENERIC, RESAMPLING, MIN_MODELS, regret
from .data import EXTERNAL_NAMES

A = "analysis"; P = f"{A}/prereg"
POOLS = ["cross-family", "logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]
RULE = ["train_err", "neg_margin_mean", "flip_rate_s03"]
GEN = [m for m in GENERIC if m not in RESAMPLING]
import os as _os
if _os.environ.get("GM_FEATLIST"):             # full-measure-set reruns of the combination schemes (gm.combo_schemes_full)
    GEN = _os.environ["GM_FEATLIST"].split(",")
COMPLEXITY = ["dof", "rand_label_fit", "param_count"]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).fillna(0.5).values


def pool_tasks(df, pool):
    d = df.assign(task=df.dataset + "/ALL") if pool == "cross-family" else df[df.family == pool].assign(task=lambda x: x.dataset + "/" + x.family)
    return [(k, g) for k, g in d.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0]


def internal():
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "self_influence", "holdout20"]],
                              on=["dataset", "family", "config_id"], how="left")
    df = pd.concat([o, load("results_pmlb")], ignore_index=True)
    return df[df.family != "cnn"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def freeze():
    os.makedirs(P, exist_ok=True)
    df = internal(); arts = {}
    for pool in POOLS:
        T = pool_tasks(df, pool)
        X = np.vstack([np.column_stack([rk(g[f]) for f in RULE]) for _, g in T]); y = np.concatenate([rk(g.test_err) for _, g in T])
        rule = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
        Xg = np.vstack([np.column_stack([rk(g[f]) if f in g else np.full(len(g), 0.5) for f in GEN]) for _, g in T])
        meta = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if pool == "cross-family" else 4,
                                 min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 verbose=-1, n_jobs=1, random_state=0).fit(Xg, y)
        for name, obj in (("rule", rule), ("meta", meta)):
            p = f"{P}/{name}_{pool}.joblib"; joblib.dump(obj, p); arts[os.path.basename(p)] = sha(p)
    # validation-free detector, exactly as in gm.detector_free (logistic, C = 0.3), fitted on all internal tasks
    from .detector_free import meta_table, task_features
    meta = meta_table(); rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0 or ds not in meta.index:
            continue
        G = g.test_err - g.train_err; share = G.var() / (G.var() + g.train_err.var() + 1e-12)
        rows.append(dict(family=fam, gap_dominates=share > 0.5, **task_features(g, meta.loc[ds])))
    T = pd.DataFrame(rows); feats = [c for c in T.columns if c not in ("family", "gap_dominates")]
    fams = sorted(T.family.unique())
    X = np.hstack([T[feats].fillna(0).values, np.array([[f == x for x in fams] for f in T.family], float)])
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X), T.gap_dominates.astype(int))
    p = f"{P}/detector.joblib"; joblib.dump(dict(scaler=sc, model=lr, feats=feats, fams=fams), p); arts["detector.joblib"] = sha(p)
    when = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    doc = f"""# Pre-registration: external validation on 18 unseen PMLB datasets

Frozen: {when}. No model had been trained on any of the datasets below when this file and the artefacts were written.

## Datasets (selection rule fixed in gm/data.py, EXTERNAL_NAMES)
{", ".join(EXTERNAL_NAMES)}

## Protocol
`python -m gm.run --collection external --mode full --families logreg,svm,knn,krr,tree,rf,gbm,mlp` with the same
configuration sampler, n_train = min(1000, n/2), test <= 5000. Artefacts below are applied unchanged.

## Frozen artefacts (SHA-256)
""" + "\n".join(f"- `{k}`: `{v}`" for k, v in arts.items()) + """

## Hypotheses (internal leave-one-dataset-out estimates in brackets)
- H1. Cross-family: the printable 3-feature rule has higher mean rho than training error [0.68 vs 0.53].
- H2. Cross-family: the frozen LightGBM meta-model has higher mean rho than the best single generic measure, training NLL [0.77 vs 0.60].
- H3. 5-fold CV has higher mean rho than every generic training-data-only measure (Table 1, generic set), within and across families [within 0.81 vs <= 0.48].
- H4. Pure complexity measures (effective dof, random-label fit, parameter count) have negative mean rho within families [-0.25 to -0.51].
- H5. The validation-free detector separates gap-dominated tasks better than chance (AUROC > 0.5) [0.78], and complexity measures rank correctly more often in flagged than in unflagged tasks [43% vs 20%].
- H6. The hold-out share detector has AUROC > 0.8 [0.92].
- H7. Complexity measures rank correctly more often when the true gap-variance share exceeds one half [71% vs 10%].
- H8. Closed-form shortcuts approach CV: k-NN LOO and RF OOB are within 0.1 of CV's mean rho in their family [both within 0.05 internally].
Each hypothesis is tested by a one-sided Wilcoxon signed-rank test over tasks (H1-H4, H8: paired) or the stated statistic, alpha = 0.05.
"""
    open(f"{P}/PREREGISTRATION.md", "w").write(doc)
    json.dump(arts, open(f"{P}/hashes.json", "w"), indent=1)
    print(doc)


def evaluate():
    arts = json.load(open(f"{P}/hashes.json"))
    for k, v in arts.items():
        assert sha(f"{P}/{k}") == v, f"artefact {k} changed after pre-registration"
    ext = load("results_external"); ext = ext[ext.family != "cnn"]
    res = {}; rows = []
    for pool in POOLS:
        rule = joblib.load(f"{P}/rule_{pool}.joblib"); meta = joblib.load(f"{P}/meta_{pool}.joblib")
        for k, g in pool_tasks(ext, pool):
            t = g.test_err.values
            s_rule = rule.predict(np.column_stack([rk(g[f]) for f in RULE]))
            s_meta = meta.predict(np.column_stack([rk(g[f]) if f in g else np.full(len(g), 0.5) for f in GEN]))
            r = dict(pool=pool, task=k)
            for name, sc in [("rule", s_rule), ("meta", s_meta)] + [(m, g[m].values) for m in GEN + ["cv_err", "holdout20", "loo_err", "oob_err"] if m in g]:
                ok = np.isfinite(sc)
                if ok.sum() >= MIN_MODELS and np.std(sc[ok]) > 0:
                    r[name] = spearmanr(sc[ok], t[ok]).correlation; r[f"reg_{name}"] = 100 * regret(sc[ok], t[ok])
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(f"{A}/prereg_tasks.csv", index=False)
    X = R[R.pool == "cross-family"]; W = R[R.pool != "cross-family"]
    def one_sided(a, b):
        d = (a - b).dropna(); return float(wilcoxon(d, alternative="greater").pvalue) if len(d) > 5 and d.abs().sum() > 0 else np.nan
    res["H1"] = dict(rule=X["rule"].mean(), train_err=X.train_err.mean(), p=one_sided(X["rule"], X.train_err))
    res["H2"] = dict(meta=X["meta"].mean(), train_nll=X.train_nll.mean(), p=one_sided(X["meta"], X.train_nll))
    best_w = max((W[m].mean(), m) for m in GEN if m in W); best_x = max((X[m].mean(), m) for m in GEN if m in X)
    res["H3"] = dict(cv_within=W.cv_err.mean(), best_within=best_w, p_within=one_sided(W.cv_err, W[best_w[1]]),
                     cv_cross=X.cv_err.mean(), best_cross=best_x, p_cross=one_sided(X.cv_err, X[best_x[1]]))
    res["H4"] = {m: dict(mean=W[m].mean(), p=float(wilcoxon(W[m].dropna(), alternative="less").pvalue)) for m in COMPLEXITY if m in W}
    # detectors and decomposition
    from .detector_free import meta_table, task_features, holdout_shares
    from .meta import data_meta
    from .data import pmlb_dataset
    mt = pd.DataFrame([data_meta(pmlb_dataset(n)) for n in EXTERNAL_NAMES]).set_index("dataset")
    det = joblib.load(f"{P}/detector.joblib"); drows = []
    for (ds, fam), g in ext.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        G = g.test_err - g.train_err; share = G.var() / (G.var() + g.train_err.var() + 1e-12)
        f = task_features(g, mt.loc[ds]); x = np.hstack([np.nan_to_num([f[c] for c in det["feats"]]), [fam == q for q in det["fams"]]])
        p = det["model"].predict_proba(det["scaler"].transform(x[None].astype(float)))[0, 1]
        raw, deb, lcb = holdout_shares(g, mt.loc[ds, "n"])
        for m in COMPLEXITY:
            if m in g and g[m].notna().sum() >= 6 and g[m].std() > 0:
                drows.append(dict(dataset=ds, family=fam, share=share, p_det=p, ho_raw=raw, measure=m,
                                  rho=spearmanr(g[m], g.test_err, nan_policy="omit").correlation))
    D = pd.DataFrame(drows); D.to_csv(f"{A}/prereg_detector.csv", index=False)
    Tk = D.drop_duplicates(["dataset", "family"]); gd = Tk.share > 0.5
    res["H5"] = dict(auroc=roc_auc_score(gd, Tk.p_det) if gd.nunique() == 2 else np.nan, base_rate=gd.mean(),
                     right_flagged=(D[D.p_det > 0.5].rho > 0).mean(), right_unflagged=(D[D.p_det <= 0.5].rho > 0).mean(),
                     flagged=int((Tk.p_det > 0.5).sum()))
    ok = Tk.ho_raw.notna()
    res["H6"] = dict(auroc=roc_auc_score(gd[ok], Tk.ho_raw[ok]) if gd[ok].nunique() == 2 else np.nan)
    res["H7"] = dict(right_gapdom=(D[D.share > 0.5].rho > 0).mean(), right_other=(D[D.share <= 0.5].rho > 0).mean(),
                     n_gapdom=int((D.share > 0.5).sum()))
    h8 = {}
    for fam, m in (("knn", "loo_err"), ("rf", "oob_err")):
        g = R[R.pool == fam]
        if m in g:
            h8[fam] = dict(shortcut=g[m].mean(), cv=g.cv_err.mean(), diff=g.cv_err.mean() - g[m].mean())
    res["H8"] = h8
    res["n_tasks_within"] = int(len(W)); res["n_datasets"] = int(X.shape[0])
    res["summary_within"] = {m: W[m].mean() for m in ["cv_err", "holdout20", "rule", "meta"] + GEN if m in W}
    res["summary_cross"] = {m: X[m].mean() for m in ["cv_err", "holdout20", "rule", "meta"] + GEN if m in X}
    json.dump(res, open(f"{A}/prereg_results.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 3) if isinstance(v, (float, np.floating)) else str(v)))
    return res


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
